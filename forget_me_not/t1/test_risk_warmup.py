"""V8 factual supervision, feedback schedule and version boundaries."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import first_hit, runner
from .packed import _frame_schedule
from .risk_warmup import CHANNELS, RiskGate, SETTINGS, current_cohort
from .test_foothold_launch import configure
from .test_precision_integration import _solver


V8 = "--precision-walk-v8"


class FirstHit(unittest.TestCase):
    def test_horizon_end_and_censoring(self):
        first, end, fault = torch.zeros(3, 11, 7, dtype=torch.bool)
        clean = torch.ones_like(first)
        clean[0, 0] = False
        first[0, :2] = True
        first[9, 2] = first[10, 3] = True
        end[2, 4:] = True
        first[2, 4] = first[3, 5] = True
        fault[3, 5] = fault[2, 6] = True
        target, valid = first_hit.targets(clean, first, end, fault)
        self.assertEqual(target[0].tolist(), [False, True, True, False, True, False, False])
        self.assertEqual(valid[0].tolist(), [False, True, True, True, True, True, False])
        self.assertTrue(target[1, 3])
        self.assertFalse(valid[2:].any())
        self.assertFalse(first_hit.targets(clean[:9], first[:9], end[:9], fault[:9])[1].any())

    def test_training_and_forecasts_use_only_assigned_arm(self):
        raw = torch.zeros(10, 4, 12)
        # All four pairs saturate identically after clipping. Assignment
        # must use the unmodified draw and the frozen rollout mean.
        mean = torch.full((10, 4, 2), 1.2)
        raw[:, :, :6:3] = mean + .1*torch.tensor([[-1, -1], [-1, 1], [1, -1], [1, 1]])
        bins = first_hit.assignment(raw, mean)
        self.assertEqual(bins[0].tolist(), list(range(4)))
        fresh = torch.zeros_like(bins, dtype=torch.bool)
        fresh[0] = True
        batch = dict(fresh=fresh, done=torch.zeros_like(fresh), first_bin=bins,
                     first_valid=fresh.clone(), first_target=fresh.clone(), first_frames=torch.eye(4)[None])
        schedule = _frame_schedule(batch, 1)
        logits = torch.zeros(4, 1, 4, requires_grad=True)
        first_hit.loss(logits, batch, schedule).backward()
        torch.testing.assert_close(logits.grad[:, 0], -.125*torch.eye(4))
        stats = first_hit.diagnostics(batch, schedule)
        self.assertEqual(stats["first200_brier"], 0)
        self.assertAlmostEqual(stats["first200_action_gain"].item(), .75**2)
        self.assertEqual([stats[f"first200_bin{i}_hits"].item() for i in range(4)], [1]*4)
        batch["first_frames"] = 1. - batch["first_frames"]
        self.assertLess(first_hit.diagnostics(batch, schedule)["first200_action_gain"], 0.)
        batch["first_frames"][0, 2, 1] = torch.nan
        self.assertEqual(first_hit.diagnostics(batch, schedule)["first200_invalid"], 1)
        batch["first_valid"].zero_()
        self.assertEqual(first_hit.loss(logits, batch, schedule), 0.)


def rollout(**override):
    row = dict(level=1, segments=1024, successes=420, arrivals=1000, falls=10,
               gait_match=.86, rollout_samples=16384, ppo_steps=8, numeric_reset=0,
               margin_positives=200, margin_tp=140, contact200_tp=110, wheel_sweep_invalid=0)
    for key in CHANNELS:
        row.update({key+"_brier": .01, key+"_positives": 200, key+"_candidates": 10000, key+"_invalid": 0})
    return dict(row, **override)


class Feedback(unittest.TestCase):
    def test_gate_after_two_windows_then_hold_on_regression_and_level_change(self):
        gate = RiskGate()
        self.assertEqual(gate.update(500, 1, rollout())["risk_gate_block"], 1)
        self.assertEqual(gate.update(501, 1, rollout())["risk_gate_block"], 6)
        ready = gate.update(502, 1, rollout())
        self.assertEqual((ready["risk_alpha"], ready["risk_alpha_next"]), (0., .001))
        self.assertEqual(gate.update(503, 1, rollout(segments=10, arrivals=10, successes=4, falls=0))["risk_alpha_next"], .002)
        self.assertEqual(gate.update(504, 1, rollout(first200_brier=.03))["risk_gate_block"], 4)
        self.assertEqual(gate.alpha, .002)
        gate.update(505, 1, rollout())
        self.assertEqual(gate.update(506, 1, rollout(level=2))["risk_gate_streak"], 0)
        self.assertEqual(gate.update(507, 2, rollout(level=2))["risk_gate_block"], 6)
        self.assertEqual(gate.alpha, .002)
        self.assertEqual(gate.update(508, 2, rollout(level=2, first200_invalid=1))["risk_gate_block"], 5)
        for i in range(509, 1515):
            gate.update(i, 2, rollout(level=2))
        self.assertEqual(gate.alpha, 1.)

    def test_current_cohort_ignores_old_maps_in_every_metric(self):
        empty = torch.zeros(12, 3, dtype=torch.bool)
        b = {k: empty.clone() for k in ("fresh", "done", "segment_done", "arrived", "success",
                                        "fall", "first_valid", "first_target", "contact_valid")}
        b["fresh"][:2] = True
        b["fresh"][1, 1] = False
        b["segment_done"][1] = True
        b["arrived"][1] = b["success"][1] = torch.tensor([True, False, True])
        b["fall"][1, 1] = True
        b["gait_match"] = torch.tensor([1., 0., 1.]).expand(12, -1)
        b["first_bin"] = empty.long()
        b["first_valid"][:] = b["contact_valid"][:] = True
        b["first_target"][0, :2] = True
        b["first_frames"] = b["contact_frames"] = torch.zeros(2, 3, 4)
        b["contact_target"] = b["first_target"][..., None].expand(-1, -1, 4)
        b["risk_frames"] = torch.zeros(2, 3, 196, 2)
        b["clearance"] = torch.ones(12, 3, 196)
        b["clearance"][:, 2] = -1.
        stats = current_cohort(b, np.array([False, True, True]))
        self.assertEqual((stats["segments"], stats["successes"], stats["falls"]), (2, 1, 1))
        self.assertEqual((stats["rollout_samples"], stats["gait_match"]), (24, .5))
        self.assertEqual((stats["first200_candidates"], stats["first200_positives"]), (3, 1))
        self.assertEqual((stats["contact200_candidates"], stats["contact200_positives"]), (12, 4))
        self.assertEqual((stats["collision_candidates"], stats["collision_positives"]), (588, 392))

    def test_sparse_bad_and_incomplete_data(self):
        for code, change in [(2, dict(first200_positives=0)), (3, dict(successes=330)),
                             (3, dict(falls=25)), (3, dict(gait_match=.82)),
                             (4, dict(contact200_tp=98)), (4, dict(margin_tp=120)),
                             (5, dict(numeric_reset=1)), (5, dict(ppo_steps=0))]:
            with self.subTest(change=change):
                self.assertEqual(RiskGate().update(501, 1, rollout(**change))["risk_gate_block"], code)
        gate = RiskGate()
        gate.update(501, 1, rollout())
        gate.update(502, 1, rollout(segments=512, successes=240, arrivals=510))
        run = dict(risk_warmup=True, first_risk_version=1, risk_schedule=SETTINGS, risk_alpha=gate.alpha)
        ckpt = dict(training=run, risk_gate=gate.snapshot())
        restored = RiskGate.restore(ckpt)
        self.assertEqual(restored.update(503, 1, rollout(segments=512, successes=240, arrivals=510)),
                         gate.update(503, 1, rollout(segments=512, successes=240, arrivals=510)))
        self.assertEqual(restored.alpha, .001)
        self.assertEqual(ckpt["risk_gate"]["total"]["segments"], 512)
        for bad in (dict(training=run), dict(ckpt, training=dict(run, risk_alpha=.7)),
                    dict(ckpt, risk_gate=dict(ckpt["risk_gate"], total={})),
                    dict(ckpt, risk_gate=dict(ckpt["risk_gate"], steps=-1))):
            with self.assertRaisesRegex(ValueError, "V8"):
                RiskGate.restore(bad)

    @unittest.skipUnless(find_spec("warp"), "requires Warp CPU")
    def test_v8_only_resume(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp, _solver(), redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            out = Path(tmp)
            flags = ["server", V8, "--device", "cpu", "--num-envs", "2", "--steps", "16", "--profile", "small",
                     "--epochs", "1", "--minibatches", "1", "--iterations", "1", "--threads", "1",
                     "--no-tensorboard", "--out", str(out)]
            with self.assertRaisesRegex(ValueError, "fresh"):
                runner.run(runner.parser(True).parse_args(flags[1:]), server=True)
            runner.main([*flags, "--fresh", "--start-level", "1"])
            runner.main(flags)
            path = out / "latest.pt"
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual((ckpt["iteration"], ckpt["total_samples"]), (2, 64))
            self.assertEqual(RiskGate.restore(ckpt).alpha, 0.)
            self.assertTrue(configure("--resume", str(path), saved=ckpt)[0].risk_warmup)
            for row in map(json.loads, (out / "metrics.jsonl").read_text().splitlines()):
                self.assertEqual((row["first200_invalid"], row["ppo_steps"], row["risk_alpha"]), (0, 1, 0))
                self.assertGreater(row["first200_candidates"], 0)
                self.assertNotIn("risk_memory_known", row)
                self.assertLess(row["first_minibatch_kl"], 1.e-4)
            with self.assertRaisesRegex(ValueError, "V8"):
                configure("--precision-walk-v7", "--resume", str(path), saved=ckpt)
            with self.assertRaisesRegex(ValueError, "V8"):
                configure(V8, "--resume", str(path), saved=dict(training=dict(ckpt["training"], risk_warmup=False)))
            with self.assertRaisesRegex(ValueError, "init-from"):
                configure(V8, "--init-from", str(path), saved=ckpt)
            with self.assertRaisesRegex(ValueError, "single"):
                configure(V8, "--precision-walk-v7")
