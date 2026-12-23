"""Precision Trot hand-off, curriculum and recurrent replay checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import torch

from . import distill
from .distill_course import Course, domain_mix, gait_name
from .distill_loss import update_student
from .distill_policy import JointStudent
from .train import make_optimizer


class TrotPresetTest(unittest.TestCase):
    base = ["--toy-root", ".", "--teacher", "trot.pt", "--preset", "trot-precision"]

    def test_default_horizon_and_matched_control_budgets(self):
        default = distill.options(self.base)
        self.assertEqual((default.steps, default.batch_envs, default.until), (128, 8, 5000))
        for steps in (32, 64, 128):
            args = distill.options(self.base + ["--steps", str(steps)])
            self.assertEqual((args.toys, args.course_max_toys), (4, 80))
            self.assertTrue(args.progressive_dr and args.adaptive_course and args.calibrate_course)
            self.assertEqual((args.vision_dr, args.delta_weight), ("v25", .3))
            self.assertEqual(domain_mix(4, args.progressive_dr), (.2, .3))
            self.assertEqual(domain_mix(80, args.progressive_dr), (.75, .70))
            self.assertEqual(args.batch_envs * steps, 1024)
            self.assertEqual(args.until * steps, 640000)
            self.assertEqual(args.layout_iters * steps, 3200)
            self.assertEqual((args.teacher_only_iters + args.anneal_iters) * steps, 48000)
            self.assertEqual(distill.probability(args, 48000 // steps), 0.)
            course = Course(promoted_at=255)
            self.assertEqual(course.teacher_floor(256, steps), .25)
            self.assertEqual(course.teacher_floor(256 + 1664 // steps, steps), 0.)

    def test_guard_and_resume(self):
        args = distill.options(self.base)
        for incompatible in (["--toys", "80"], ["--vision-dr", "off"], ["--eval-teacher"],
                             ["--init-student", "cat.pt"], ["--course-max-toys", "96"]):
            with self.assertRaises(SystemExit):
                distill.options(self.base + incompatible)
        teacher = SimpleNamespace(settings={"gait": "cat-smooth"}, toys=80, fan_fov_deg=112,
                                  finish_lead_m=.15, toy_shapes="rich")
        with self.assertRaises(ValueError):
            distill._check_teacher(args, teacher)
        teacher.settings["gait"] = "trot-precision"
        distill._check_teacher(args, teacher)
        saved, _ = distill._objectives(args, {})
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.pt"
            path.touch()
            resumed = distill.options(self.base + ["--resume", str(path)])
            restored, _ = distill._objectives(resumed, dict(saved, lr=args.lr))
            self.assertEqual(restored, saved)
            self.assertEqual((resumed.steps, resumed.batch_envs), (128, 8))
            with self.assertRaisesRegex(ValueError, "preset"):
                distill._objectives(resumed, {})

    def test_gait_family_not_guessed_from_shared_speed(self):
        for name in ("cat-smooth", "trot-precision"):
            self.assertEqual(gait_name(1., name), name)
        self.assertEqual(gait_name(.2), "cat-smooth")
        self.assertEqual(gait_name(.8), "trot-precision")
        with self.assertRaises(ValueError):
            gait_name(1., "trot")

    def test_long_replay_keeps_visual_gradients_with_multiple_resets(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        torch.manual_seed(42)
        m = JointStudent()
        ticks = torch.arange(128)[:, None]
        steps = ticks.expand(-1, 2).clone()
        steps[31:, 0] -= 31
        steps[79:, 1] -= 79
        done = torch.zeros_like(steps, dtype=torch.bool)
        done[30, 0] = done[78, 1] = True
        obs = torch.randn(128, 2, 44)
        phase = steps * (.02 * 3.2 * 2. * torch.pi)
        obs[..., -2:] = torch.stack((phase.sin(), phase.cos()), -1)
        batch = dict(proprio=obs, command=torch.rand(128, 2, 5), depth=torch.rand(128, 2, 42, 72),
                     done=done, valid=torch.ones_like(done), fresh=steps % 5 == 0,
                     choice=torch.zeros(128, 2, m.actor.long_term_length, dtype=torch.bool),
                     teacher=m.home + torch.randn(128, 2, 12) * .05, motion=torch.zeros(128, 2, 3))
        result = update_student(m, make_optimizer(m, .0001), m.initial(2), batch, 1, delta_weight=.3)
        self.assertEqual((result["student_updates"], result["delta_pairs"]), (1, 252))
        self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0
                            for p in m.actor.observation_encoders.parameters()))


if __name__ == "__main__":
    unittest.main()
