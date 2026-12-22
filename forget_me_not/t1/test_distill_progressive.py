"""Checks for the optional first-level calibration, mixed DR and PPO phase."""
from dataclasses import asdict
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import distill
from .distill_course import Course, domain_mix
from .distill_rollout import traversal_reward
from .vision_dr import Episodes, V25_RAMP_STEPS


def reference(sha, goals, gentle, *, share=.20):
    row = dict(episodes=100, goals=goals, clean_goals=gentle, gentle_goals=gentle, faults=0)
    return dict(task="toys-distill", mode="teacher", dr="deploy", toys=4, num_envs=100,
                physics_full_probability=share, results=[dict(sha256=sha,
                summary={k: v * 2 for k, v in row.items()},
                layouts=[dict(seed=1_000_000 + i, **row) for i in range(2)])])


class TestProgressive(unittest.TestCase):
    def test_calibrate_before_learning(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            pinned = root / "frozen_teacher.pt"
            pinned.write_bytes(b"fixed")
            teacher = SimpleNamespace(sha256=distill.digest(pinned))
            args = distill.options(["--toy-root", ".", "--teacher", str(pinned), "--seed", "0",
                                    "--adaptive-course", "--progressive-dr", "--layouts", "2",
                                    "--num-envs", "100", "--out", d])
            self.assertTrue(args.calibrate_course)
            c = distill._course(args, 80, {})
            self.assertEqual(c.toys, 4)
            def evaluate(trial):
                self.assertTrue(trial.progressive_dr and trial.eval_teacher)
                (trial.out / "evaluation.json").write_text(json.dumps(reference(teacher.sha256, 75, 50)))
            with patch.object(distill, "evaluate", side_effect=evaluate) as score:
                distill._calibrate(args, c, teacher, 2)
                distill._calibrate(args, Course(**asdict(c)), teacher, 2)
                score.assert_called_once()
            self.assertEqual(c.thresholds(), (.675, .45))
            self.assertEqual(c.episodes, 0)
            s = dict(episodes=2048, goals=1600, gentle_goals=1024, faults=0)
            self.assertEqual(c.observe(s), "pass")
            self.assertEqual(c.observe(dict(s, faults=1)), "hold")
            self.assertEqual(c.observe(s), "pass")
            self.assertEqual(c.observe(s), "promote")
            self.assertEqual(c.thresholds(), (.75, .50))

    def test_gate_bounds_and_incompatible_domain(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "ref.json"
            c = Course.start(80, adaptive=True, progressive_dr=True)
            for prob, goals, gentle in ((.75, 60, 40), (.2, 0, 0)):
                path.write_text(json.dumps(reference("a", goals, gentle, share=prob)))
                with self.assertRaises(ValueError):
                    c.add_reference(path, "a")
            path.write_text(json.dumps(reference("a", 40, 30)))
            c.add_reference(path, "a")
            self.assertEqual(c.thresholds(), (.65, .40))
            path.write_text(json.dumps(reference("a", 100, 100)))
            c.add_reference(path, "a")
            self.assertEqual(c.thresholds(), (.75, .50))
            data = reference("a", 80, 60)
            data["results"][0]["layouts"][0]["seed"] += 1
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                c.add_reference(path, "a")

    def test_domain_schedule_and_partial_resets(self):
        self.assertEqual(domain_mix(4, False), (.75, .70))
        self.assertEqual([domain_mix(n, True) for n in (4, 12, 32, 64, 80)],
                         [(.20, .30), (.40, .50), (.60, .70), (.75, .70), (.75, .70)])
        cam = Episodes(2, 10, "v25")
        cam.light_probability = 1.
        cam.reset(np.array([True, True]), V25_RAMP_STEPS)
        cam.light_probability = 0.
        cam.reset(np.array([True, False]), V25_RAMP_STEPS)
        self.assertEqual(cam.params["strength"].tolist(), [1., 0.])

    def test_ppo_transfer_and_resume(self):
        args = distill.options(["--toy-root", ".", "--teacher", "t", "--ppo-from", "student.pt",
                                "--delta-weight", ".3", "--progressive-dr", "--adaptive-course"])
        config, ppo = distill._objectives(args, {})
        self.assertEqual((args.teacher_only_iters, args.demo_fraction, args.lr), (0, 0., 1e-5))
        self.assertEqual((ppo.std, ppo.epochs), (.03, 3))
        restored = distill.options(["--toy-root", ".", "--teacher", "t"])
        restored.resume = Path("latest.pt")
        cfg, obj = distill._objectives(restored, dict(config, lr=1e-5))
        self.assertEqual((cfg, obj), (config, ppo))
        self.assertEqual(restored.delta_weight, .3)
        with self.assertRaises(ValueError):
            distill._objectives(restored, dict(lr=1e-4))

    def test_ppo_reward_prefers_clean_progress(self):
        zero = torch.zeros(5)
        goal = torch.tensor([True, True, False, False, False])
        r = traversal_reward(dict(step_dx_m=torch.tensor([.004, .004, .004, 0., 0.]),
                                  goal=goal, episode_toy_events=zero, episode_peak_toy_force_n=zero,
                                  fall=zero, outside=zero, timeout=torch.tensor([0., 0., 0., 0., 1.]),
                                  toy_events=torch.tensor([0, 1, 0, 0, 0]),
                                  toy_event_severity_delta=zero, toy_contact_s=zero))
        self.assertTrue((r[:-1] > r[1:]).all())


if __name__ == "__main__":
    unittest.main()
