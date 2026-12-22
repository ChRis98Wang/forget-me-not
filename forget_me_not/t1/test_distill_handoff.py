"""Regression tests for matched selection and the student-only course boundary."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import distill
from .distill_loss import update_student
from .distill_policy import JointStudent
from .train import make_optimizer, replay


class HandoffTest(unittest.TestCase):
    def test_legacy_defaults_reproduce_the_original_objective(self):
        args = distill.options(["--toy-root", ".", "--teacher", "t.pt"])
        self.assertEqual(distill._imitation_config(args, {}), dict(demo_fraction=.125, swing_weight=2.))
        args.demo_fraction = args.swing_weight = None
        args.resume = Path("latest.pt")
        self.assertEqual(distill._imitation_config(args, {}), {})
        self.assertEqual((args.demo_fraction, args.swing_weight), (0., 1.))
        args.demo_fraction = args.swing_weight = None
        cfg = dict(demo_fraction=.2, swing_weight=1.75)
        self.assertEqual(distill._imitation_config(args, cfg), cfg)

    def test_select_and_pin_before_training(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            a, b = root / "a.pt", root / "b.pt"
            a.write_bytes(b"a")
            b.write_bytes(b"b")
            args = distill.options(["--toy-root", ".", "--select-teacher", "--teacher", str(a),
                                    "--teacher", str(b), "--out", d, "--num-envs", "10"])
            def evaluate(level):
                a.write_bytes(b"new trainer weights")  # original path changes during eval
                results = []
                for idx, path in enumerate(level.teacher):
                    counts = dict(episodes=10, goals=9, clean_goals=5, gentle_goals=8-idx, faults=0)
                    results.append(dict(checkpoint=str(path), sha256=distill.digest(path), iteration=idx+1,
                                        layouts=[dict(seed=seed, **counts) for seed in (1, 2)],
                                        summary={k: 2 * v for k, v in counts.items()}))
                return dict(task=distill.TASK, mode="teacher", dr="deploy", toys=level.toys,
                            num_envs=10, results=results)
            with patch.object(distill, "evaluate", side_effect=evaluate) as score:
                distill.select(args)
            self.assertEqual([x.args[0].toys for x in score.call_args_list], [4, 16, 64, 80])
            path = root / "selection.json"
            start = distill.options(["--toy-root", ".", "--teacher-selection", str(path)])
            self.assertTrue(start.curriculum)
            self.assertEqual(start.teacher[0].read_bytes(), b"a")
            self.assertEqual(start.expected_sha, distill.digest(start.teacher[0]))
            path.write_text(json.dumps(dict(task=distill.TASK, winner=None)))
            with self.assertRaises(SystemExit):
                distill.options(["--toy-root", ".", "--teacher-selection", str(path)])

    def test_weighted_swing_excludes_invalid_and_is_split_invariant(self):
        torch.manual_seed(43)
        m = JointStudent()
        opt = make_optimizer(m, 0.)
        initial = m.initial(3)
        b = dict(proprio=torch.zeros(5, 3, 44), command=torch.randn(5, 3, 5),
                 depth=torch.rand(5, 3, 42, 72), fresh=torch.zeros(5, 3, dtype=torch.bool),
                 done=torch.zeros(5, 3, dtype=torch.bool), valid=torch.ones(5, 3, dtype=torch.bool),
                 choice=torch.zeros(5, 3, m.actor.long_term_length, dtype=torch.bool),
                 teacher=m.home + torch.randn(5, 3, 12)*.1, motion=torch.zeros(5, 3, 3),
                 swing=torch.zeros(5, 3, 4, dtype=torch.bool), takeover=torch.zeros(5, 3, dtype=torch.bool))
        b["fresh"][0] = True
        b["valid"][:2, 0] = False
        b["teacher"][~b["valid"]] = float("nan")
        b["swing"][1:, :, 2] = True
        b["takeover"][:, 1] = True
        v = b["valid"]
        with torch.no_grad():
            out = replay(m, initial, b)
            error = (m.decode(out["mean"])[v] - b["teacher"][v]).abs()
            joint = torch.nn.functional.smooth_l1_loss(m.decode(out["mean"], clamp=False)[v],
                        b["teacher"][v], beta=.05, reduction="none").view(-1, 4, 3).mean(-1)
            w = 1. + b["swing"][v].float()
            loss = ((joint * w).sum(-1) / w.sum(-1)).mean().item()
        stats = update_student(m, opt, initial, b, 3, swing_weight=2.)
        self.assertAlmostEqual(stats["joint_loss"], loss, places=6)
        for name, mask in (("swing", b["swing"]), ("stance", ~b["swing"]),
                           ("teacher", b["takeover"]), ("student", ~b["takeover"])):
            expected = error.reshape(-1, 4, 3)[mask[v]].mean().item()
            self.assertAlmostEqual(stats[name+"_mae_rad"], expected, places=6)
        self.assertAlmostEqual(stats["copy_mae_rad"], (b["teacher"][v]-m.home).abs().mean().item(), places=6)
        split = update_student(m, opt, initial, b, 2, swing_weight=2.)
        for key in stats:
            self.assertAlmostEqual(split[key], stats[key], delta=1.e-5)
