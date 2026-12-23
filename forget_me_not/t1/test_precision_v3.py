"""V3 launch, supervision, packet timing and controller contracts."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import gait, precision_play, precision_terrain as terrain, precision_walk as walk, runner, train
from .curriculum import EpisodeTracker
from .inference import T1Controller
from .policy import T1Policy
from .uwb import UWBWaypoint


def setup(*flags, ckpt=None):
    args = runner.parser(True).parse_args(["--device", "cpu", "--precision-walk-v3", *flags])
    _, _, cfg, course = runner.configure(args, ckpt or {}, True)
    return args, cfg, course


class PrecisionV3(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_entry_and_version_guards(self):
        args, cfg, course = setup()
        self.assertTrue(cfg["walk_reward_v3"] and not cfg["walk_reward_v2"])
        self.assertEqual((course.level, course.min_level, course.max_level, course.window), (0, 0, 9, 2048))
        self.assertEqual((args.engine, args.profile, args.num_envs, args.steps), ("isaaclab", "paper", 512, 64))
        self.assertEqual((args.dr_preset, args.vision_dr, args.lab_tof), ("deploy", "v25", "enhanced"))
        old = dict(training=dict(precision_walk=True, toy_objective=terrain.OBJECTIVE))
        with self.assertRaisesRegex(ValueError, "init-from"):
            setup("--resume", "v2.pt", ckpt=old)
        v3 = dict(training=dict(precision_walk=True, toy_objective=terrain.V3_OBJECTIVE), env=cfg)
        args = runner.parser(True).parse_args(["--precision-walk-v2", "--resume", "v3.pt"])
        with self.assertRaisesRegex(ValueError, "init-from"):
            runner.configure(args, v3, True)
        with patch.object(runner, "resolve_device", return_value=torch.device("cuda:0")):
            self.assertEqual(setup("--device", "cuda")[0].cuda_budget_gib, 20.)
            for budget in ("0", "21"):
                with self.assertRaisesRegex(ValueError, "budget"):
                    setup("--device", "cuda", "--cuda-budget-gib", budget)

    def test_strict_promotion_and_preparation(self):
        _, cfg, course = setup()
        tracker = EpisodeTracker(1, cfg, course)
        for count in (2, 4, 8, 12, 16):
            level = course.level
            self.assertEqual(tracker.metrics()["toy_count"], count)
            course.record(2048, 1331, arrived=2048)
            self.assertEqual(course.streak, 0)
            course.record(2048, 1332)
            self.assertEqual(course.level, level)
            course.record(2048, 1332)
            self.assertEqual(course.level, level+1)
        for _ in range(12):
            course.record(2048, 0, arrived=2048)
        self.assertEqual(course.level, 0)
        task = SimpleNamespace(speed=.2, goal_rng=torch.Generator().manual_seed(12))
        yaw = torch.linspace(-math.pi, math.pi, 100)
        for level, (lo, hi, degrees) in terrain.PREPARATION.items():
            cap = terrain.V3_LEVELS[level][1]
            goal, _, length, seconds, _ = walk.goals(task, torch.zeros(100, 2), yaw, cap, level)
            self.assertTrue(((length >= lo) & (length <= hi)).all())
            self.assertTrue(((length / (seconds-2.)) <= cap+1.e-6).all())
            relative = torch.atan2(goal[:, 1], goal[:, 0])-yaw
            self.assertTrue((relative.cos() >= math.cos(math.radians(degrees))-1.e-6).all())

    def test_spatial_loss_gradient_is_local_and_fresh(self):
        logits = torch.zeros(3, 1, 81, requires_grad=True)
        height = torch.zeros_like(logits)
        height[:2, :, [0, 54]] = .05
        pose = torch.zeros(3, 1, 4)
        pose[..., 2] = .4
        fresh = torch.tensor([[True], [False], [True]])
        _, scores = train.occupancy_loss(logits, height, pose, fresh, contrast=True)
        scores["toy_occ_contrast"].backward()
        for first in (0, 54):
            self.assertLess(logits.grad[0, 0, first], 0)
            self.assertGreater(logits.grad[0, 0, first+1], 0)
        self.assertFalse(logits.grad[1:].any())
        self.assertNotIn("toy_occ_contrast", train.occupancy_loss(logits, height, pose, fresh)[1])

    def test_nonfinite_action_rejected_before_clipping(self):
        ctrl = T1Controller(T1Policy("small"))
        with patch.object(ctrl.policy, "act", return_value=(torch.full((1, 12), torch.inf), None, None)):
            with self.assertRaises(FloatingPointError):
                ctrl.step(time_s=0., omega=np.zeros(3), gravity=[0., 0., -1.], q=gait.HOME,
                          qd=np.zeros(12), command=[.2, 0., 0.], depth_m=np.ones((42, 72)), depth_time_s=0.)
        self.assertIsNone(ctrl.time_s)

    @unittest.skipUnless(find_spec("warp"), "Play requires Warp")
    def test_play_replays_real_packet_adapter(self):
        with TemporaryDirectory() as folder, torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(42)
            import warp as wp
            key = "log_level" if hasattr(wp, "LOG_WARNING") else "quiet"
            self.addCleanup(setattr, wp.config, key, getattr(wp.config, key))
            path = Path(folder) / "v3.pt"
            out = path.with_suffix(".npz")
            model = T1Policy("small", "waypoint", "tof_v25")
            model.enable_fmn_toys(precision_walk=True, walk_reward_v3=True)
            _, cfg, _ = setup()
            torch.save(dict(env=cfg, profile="small", training=dict(fmn_toys=True, lab_tof="enhanced"),
                            model=model.state_dict(), curriculum=dict(level=0)), path)
            with redirect_stdout(StringIO()):
                precision_play.main([str(path), "--distance", ".2", "--directions", "0", "90", "--data", str(out)])
            with np.load(out) as log:
                self.assertEqual(len(np.unique(log["trial"])), 2)
                self.assertEqual(log["raw_m"].shape[1:], (190, 288))
                self.assertEqual(log["depth_m"].shape[1:], (42, 72))
                fields = [log[k] for k in ("time_s", "uwb_time_s", "uwb_xy", "heading_estimate",
                                           "goal_xy", "goal_yaw", "waypoint")]
                for now, stamp, xy, heading, goal, yaw, cmd in zip(*fields):
                    if now == 0.:
                        nav, last_stamp = UWBWaypoint(), -math.inf
                    if stamp != last_stamp:
                        nav.update(stamp, xy, received_s=now)
                        last_stamp = stamp
                    expected = nav.command(now, heading, goal, yaw, cmd[4])
                    np.testing.assert_allclose(cmd, expected, atol=1.e-6)

    @unittest.skipUnless(find_spec("isaaclab_newton"), "Requires Isaac Lab Newton")
    def test_switch_and_partial_reset_preserve_active_uwb_clock(self):
        from .lab_env import LabEnv
        _, cfg, course = setup()
        env = LabEnv(2, cfg, 42, torch.device("cpu"), lab_tof_mode="enhanced")
        self.addCleanup(env.close)
        tracker = EpisodeTracker(2, cfg, course)
        env.reset()
        env.state["goal"][1] = env.physics.qpos[1, :2]
        obs, metrics, done, _, _ = env.step_torch(torch.zeros(2, 12), tracker)
        self.assertFalse(done.any())
        self.assertTrue(metrics["waypoint_switch"][1])
        self.assertEqual(env.state["uwb_age_ms"].round().tolist(), [120., 120.])
        before = obs["command"][1].clone()
        after = env.reset_done(np.array([True, False]), cfg)
        torch.testing.assert_close(after["command"][1], before)
        self.assertEqual(env.state["uwb_age_ms"].round().tolist(), [100., 120.])
