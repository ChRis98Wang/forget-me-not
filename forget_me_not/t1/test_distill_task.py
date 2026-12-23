"""Task registration, Toy Lab wiring, and teacher-free student evaluation."""
from importlib.util import find_spec
from pathlib import Path
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from .distill import _verify_graph, options, probability


class CliTest(unittest.TestCase):
    def test_graph_smoke_requires_replay_on_each_new_layout(self):
        sim = SimpleNamespace(ticks=60, graph_warmup_ticks=5, replays=55)
        env = SimpleNamespace(sim=sim, cfg=SimpleNamespace(decimation=5))
        _verify_graph(env, True, smoke_steps=12)
        for sim.ticks, sim.replays in ((5, 0), (55, 50), (60, 54)):
            with self.assertRaises(RuntimeError):
                _verify_graph(env, True, smoke_steps=12)
        _verify_graph(env, False, smoke_steps=12)

    def test_registration_and_schedule(self):
        root = Path(__file__).resolve().parents[2]
        for prefix in (["lab"], ["lab", "smoke"]):
            result = subprocess.check_output(
                ["bash", root / "t1.sh", *prefix, "toys-distill", "--help"], text=True)
            self.assertIn("--eval-student", result)
        args = options(["--toy-root", ".", "--teacher", "frozen.pt"])
        self.assertEqual([probability(args, i) for i in (1, 250, 875, 1500, 2000)], [1., 1., .5, 0., 0.])
        self.assertEqual((args.toys, args.vision_dr), (4, "v25"))
        self.assertTrue(args.curriculum)
        fixed = options(["--toy-root", ".", "--teacher", "frozen.pt", "--toys", "64"])
        self.assertEqual((fixed.toys, fixed.curriculum), (64, False))
        test = options(["--toy-root", ".", "--eval-student", "student.pt"])
        self.assertFalse(test.teacher)
        self.assertEqual((test.toys, test.curriculum), (64, False))
        self.assertNotEqual(test.seed, args.seed)


@unittest.skipUnless(find_spec("t1") and find_spec("qyro_t1") and find_spec("isaaclab"),
                     "Requires the Toy Lab checkout and Lab runtime")
class DirectTaskTest(unittest.TestCase):
    def test_student_clock_uses_real_deadline_and_last_tick_goal_wins(self):
        from .distill_env import scene
        from .distill_policy import JointStudent
        from .distill_rollout import Stream

        args = options(["--toy-root", ".", "--device", "cpu", "--num-envs", "3",
                        "--eval-student", "fast.pt", "--toys", "4", "--progressive-timeout", "--toy-shapes", "rich"])
        args.out, args.teacher_speed, args.adaptive_speed = None, 1., True
        env = scene(args, 77, 4, None)
        self.addCleanup(env.close)
        env.begin_rollout(1)
        legs = env.legs
        self.assertEqual(env.max_episode_length, 1100)
        self.assertEqual(legs.task.toy_shapes, "rich")
        self.assertTrue(legs.task.adaptive_speed)
        self.assertEqual((legs.task.finish_lead_m, legs.task.fan_fov_deg), (.15, 112))
        self.assertEqual((legs.settings["gait"], legs.settings["speed"], legs.settings["frequency"]),
                         ("trot-precision", 1., 3.2))
        stream = Stream(env, None, JointStudent("small", legs.lo, legs.hi), 77, "off")
        obs = stream._sensors(legs, legs.policy_state())
        torch.testing.assert_close(obs["command"][:, -1], torch.full((3,), 22.))
        env.episode_length_buf[:] = torch.tensor([899, 1099, 1099])
        torch.testing.assert_close(legs.remaining, torch.tensor([4.02, .02, .02]))
        legs.qpos[2, 0] = 3.17  # crossed the real line but short of the virtual waypoint
        def observe(control, after, force, contact):
            self.assertEqual((tuple(force.shape), tuple(contact.shape)), ((3, 13, 3), (3, 4)))
            return dict(sampled_x=after[0][:, 0].clone())
        legs.foot_observer = observe
        env.step(legs.feedback.home.expand(3, 12))
        self.assertEqual(legs.info["timeout"].tolist(), [False, True, False])
        self.assertEqual(legs.info["goal"].tolist(), [False, False, True])
        self.assertGreater(legs.info["sampled_x"][2], 3.12)
        self.assertEqual(env.episode_length_buf.tolist(), [900, 0, 0])
        torch.testing.assert_close(legs.remaining, torch.tensor([4., 22., 22.]))

    def test_80_toy_dr_belongs_to_completing_episode_before_reset(self):
        from .distill_env import scene
        from .distill_policy import JointStudent
        from .distill_rollout import Stream
        from .vision_dr import V25_RAMP_STEPS

        teacher = SimpleNamespace(bind=lambda legs: None,
                                  angles=lambda legs, measured: legs.feedback.home.expand(legs.n, 12).clone())
        args = options(["--toy-root", ".", "--teacher", "test.pt", "--num-envs", "4",
                        "--device", "cpu", "--toys", "80"])
        args.out = None
        env = scene(args, 77, 80, teacher)
        self.addCleanup(env.close)
        env.begin_rollout(1)
        env.max_episode_length = 3
        legs = env.legs
        env.episode_length_buf[0] = 2
        stream = Stream(env, teacher, JointStudent("small", legs.lo, legs.hi), 77, "v25")
        before = legs.dynamics.intensity.clone()
        after = float(before[0]) != 1.
        reset = legs.dynamics.reset
        def change_strength(ids):
            reset(ids)
            legs.dynamics.intensity[ids] = 1. if after else .2
        with patch.object(legs.dynamics, "reset", side_effect=change_strength):
            _, batch, scores = stream.collect(1, V25_RAMP_STEPS, 0.)
        self.assertEqual(scores["episodes"], 1)
        dr = scores["domain"]
        self.assertEqual(dr["dr_full_episodes"], int(before[0] == 1.))
        self.assertEqual(dr["dr_weak_episodes"], int(before[0] < 1.))
        self.assertEqual(dr["dr_physics_full_share"], float(before.eq(1.).float().mean()))
        self.assertEqual(dr["dr_vision_ramp"], 1.)
        self.assertEqual(dr["dr_vision_strength_mean"], dr["dr_vision_heavy_share"])
        self.assertTrue(40 <= dr["dr_vision_delay_ms_mean"] <= 120)
        self.assertFalse(set(dr).intersection(batch))
        torch.testing.assert_close(before[1:], legs.dynamics.intensity[1:])
        self.assertNotEqual(before[0], legs.dynamics.intensity[0])

    def test_no_ik_on_student_rollout_or_reset(self):
        from t1 import world_reference
        from .distill_env import scene
        from .distill_policy import JointStudent
        from .distill_rollout import Stream, report

        args = options(["--toy-root", ".", "--eval-student", "demo.pt", "--device", "cpu",
                        "--num-envs", "3", "--toys", "8"])
        args.out = None
        env = scene(args, 72, 8, None)
        self.addCleanup(env.close)
        env.begin_rollout(1)
        env.max_episode_length = 4
        legs = env.legs
        model = JointStudent("small", legs.lo, legs.hi).eval()
        stream = Stream(env, None, model, 72, "v25")
        with patch.object(world_reference, "prepare", side_effect=AssertionError("teacher queried")), \
                patch("forget_me_not.t1.distill_env.supervision_targets", side_effect=AssertionError("labels queried")), \
                patch.object(legs.task.gait, "reference", side_effect=AssertionError("used IK")):
            scores = report(stream.evaluate())
            self.assertEqual(scores["episodes"], 3)
            self.assertEqual(scores["faults"], 0)
            self.assertEqual(scores["timeouts"], 3)
            self.assertTrue(stream.reset.all())
            self.assertFalse(stream.state.any())
            torch.testing.assert_close(stream.previous_q, model.home.expand(3, 12))
            self.assertTrue(legs.feedback.intensity.gt(0).any())

    def test_takeover_is_per_episode_and_only_student_scores_count(self):
        from .distill_env import scene
        from .distill_policy import JointStudent
        from .distill_rollout import Stream

        class FixedTeacher:
            def bind(self, legs):
                pass

            def angles(self, legs, measured):
                self.seen = measured
                self.command = legs.feedback.home.expand(legs.n, 12).clone()
                self.command[:, 0] += .08
                return self.command

        teacher = FixedTeacher()
        args = options(["--toy-root", ".", "--teacher", "demo.pt", "--num-envs", "3",
                        "--device", "cpu", "--toys", "8"])
        args.out = None
        env = scene(args, 77, 8, teacher)
        self.addCleanup(env.close)
        env.begin_rollout(1)
        env.max_episode_length = 3
        legs = env.legs
        stream = Stream(env, teacher, JointStudent("small", legs.lo, legs.hi), 77, "off")
        measured = legs.policy_state()
        initial, batch, stats = stream.collect(1, 0, 1.)
        self.assertIs(measured, teacher.seen)
        torch.testing.assert_close(legs.target, teacher.command)
        torch.testing.assert_close(batch["teacher"][0], teacher.command)
        self.assertEqual(stats["teacher_fraction"], 1.)
        self.assertIn("teacher_forward_mps", stats["domain"])
        self.assertNotIn("student_forward_mps", stats["domain"])
        self.assertEqual(stats["domain"]["dr_full_episodes"] + stats["domain"]["dr_weak_episodes"], 0)
        self.assertNotIn("dr_vision_ramp", stats["domain"])
        self.assertFalse(any(k.startswith("dr_") for k in batch))
        _, batch, stats = stream.collect(5, 1, 0.)
        self.assertAlmostEqual(stats["teacher_fraction"], .4)
        self.assertIn("teacher_forward_mps", stats["domain"])
        self.assertIn("student_forward_mps", stats["domain"])
        self.assertEqual(batch["terrain_target"].shape, (5, 3, 324))
        self.assertEqual(batch["contact_target"].shape, (5, 3))
        self.assertNotIn("teacher_risk", batch)
        self.assertEqual(stats["episodes"], 3)
        self.assertEqual(stats["teacher_only"]["episodes"], 3)
        self.assertEqual(batch["takeover"][:, 0].tolist(), [True, True, False, False, False])
        self.assertEqual(batch["done"][:, 0].tolist(), [False, True, False, False, True])
        self.assertTrue(batch["fresh"][2].all())
        self.assertFalse(batch["motion"][2].any())
        self.assertTrue(batch["valid"].all())
        self.assertFalse(initial.any())

        env.reset()
        stream = Stream(env, teacher, JointStudent("small", legs.lo, legs.hi), 77, "off", demo_fraction=1/3)
        _, batch, stats = stream.collect(6, 0, 0.)
        self.assertEqual(stream.demo_count, 1)
        self.assertTrue((batch["takeover"] == stream.demo).all())
        self.assertEqual((stats["episodes"], stats["teacher_only"]["episodes"]), (4, 2))
        self.assertEqual(stats["timeouts"], 4)
        dr = stats["domain"]
        self.assertEqual(dr["dr_full_episodes"] + dr["dr_weak_episodes"], 4)
        self.assertEqual(dr["dr_full_goals"] + dr["dr_weak_goals"], 0)
        self.assertGreater(dr["dr_floor_mu_min"], 0.)
        self.assertLessEqual(dr["dr_floor_mu_max"], 4.5)
        self.assertEqual(batch["swing"].shape, (6, 3, 4))


if __name__ == "__main__":
    unittest.main()
