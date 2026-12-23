"""Playback must preserve the standalone student evaluation input and clock."""
from dataclasses import asdict
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from . import distill_play as play, lab_tof
from .distill_course import Course


def options(*flags):
    return play.options(["--toy-root", ".", "--checkpoint", "student.pt", "--device", "cpu", *flags])


class StudentPlayTest(unittest.TestCase):
    def test_defaults_restore_student_course_and_sync_geometry(self):
        args = options()
        self.assertTrue(args.paused and args.tof)
        self.assertFalse(args.lab_graph or args.headless)
        course = Course.start(80)
        course.level = 3
        cfg = dict(teacher_speed=1., gait="trot-precision", toy_shapes="rich", sync_read=True,
                   fan_fov_deg=112, finish_lead_m=.15, contact_cone="elliptic", progressive_dr=True,
                   vision_geometry=dict(renderer="warp_toy_mesh"), teacher_toys=80, toys=4, seed=13)
        ck = dict(config=cfg, course=asdict(course))
        a = play.configuration(args, ck)
        self.assertEqual((a.toys, a.seed, a.contact_cone, a.student_gait), (12, 13, "elliptic", "trot-precision"))
        self.assertEqual(a.heavy_probability, .50)
        self.assertTrue(a.eval and not a.eval_teacher)
        self.assertEqual(a.num_envs, 1)
        self.assertIsNone(a.out)
        b = play.configuration(options("--headless", "--toys", "64", "--no-tof", "--seed", "3"), ck)
        self.assertFalse(b.tof or b.paused)
        self.assertEqual((b.toys, b.seed, b.heavy_probability), (64, 3, .70))
        del ck["course"]
        self.assertEqual(play.configuration(args, ck).toys, 4)

    def test_color_limits_and_missing_measurements(self):
        rgb = play.depth_rgb(np.array([[.25, 1., 5.99, 6., .01, np.nan]]))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertFalse(rgb[0, 3:].any())
        self.assertTrue(rgb[0, :3].any(-1).all())
        self.assertGreater(rgb[0, 0, 0], rgb[0, 2, 0])

    @unittest.skipUnless(find_spec("warp"), "optional Warp runtime missing")
    @torch.no_grad()
    def test_headless_commands_and_export_match_uninstrumented_stream(self):
        from .distill_policy import JointStudent
        from .distill_rollout import Stream
        from .vision_dr import V25_RAMP_STEPS

        def stub_env():
            p = torch.tensor([[0., 0., .4]])
            q = torch.zeros(1, 14)
            state = (p, torch.eye(3)[None], p * 0, p * 0, q, q)
            task = SimpleNamespace(toys=[], waypoint=lambda *a, **k: torch.tensor([[1., 0., 0., 1., .7]]))
            done = torch.tensor([False])
            legs = SimpleNamespace(task=task, policy_state=lambda: state, state=lambda: state,
                                   did_reset=True, remaining=None, route=None, actuated=torch.arange(12),
                                   dynamics=SimpleNamespace(intensity=torch.ones(1)), phase=torch.zeros(1),
                                   info={k: done for k in ("numeric_reset", "outside", "fall", "goal", "timeout",
                                                          "episode_toy_events", "episode_peak_toy_force_n")},
                                   transition=dict(done=done))
            def step(q):
                legs.did_reset = False
                legs.target = q
                p[:, 0] += .01
                legs.phase += .02
            return SimpleNamespace(legs=legs, num_envs=1, device="cpu", begin_rollout=Mock(),
                                   step=Mock(side_effect=step), step_dt=.02)

        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            path = Path(tmp) / "tof.npz"
            a = play.configuration(options("--headless", "--dump-tof", str(path), "--steps", "7"),
                                   dict(config=dict(seed=34, toys=4)))
            a.iteration = 1
            for sync in (True, False):
                model = JointStudent(sync_read=sync).eval()
                env, ref = stub_env(), stub_env()
                torch.manual_seed(7)
                result = play.play(env, model, a, "")
                self.assertEqual((result["reason"], result["steps"]), ("truncated", 7))
                self.assertEqual(env.step.call_count, 7)
                torch.manual_seed(7)
                stream = Stream(ref, None, model, a.seed, a.vision_dr,
                                vision_seed_mode=a.vision_seed_mode, heavy_probability=a.heavy_probability)
                with np.load(path) as data:
                    self.assertEqual(data["raw_m"].shape, (7, 190, 288))
                    self.assertEqual(data["policy_m"].shape, (7, 42, 72))
                    np.testing.assert_allclose(data["time_s"], np.arange(7) * .02)
                    np.testing.assert_allclose(data["age_s"][:5], np.arange(5) * .02)
                    np.testing.assert_array_equal(data["fresh"][:5], [True, False, False, False, False])
                    reduced = lab_tof.reduce_depth(torch.from_numpy(data["raw_m"]))
                    np.testing.assert_array_equal(reduced, data["policy_m"])
                    for tick in range(7):
                        row = stream._step(V25_RAMP_STEPS + tick, None)
                        np.testing.assert_array_equal(row["depth"][0], data["policy_m"][tick])
                        self.assertEqual(row["fresh"][0].item(), data["policy_fresh"][tick])
                        torch.testing.assert_close(env.step.call_args_list[tick].args[0], ref.legs.target)
