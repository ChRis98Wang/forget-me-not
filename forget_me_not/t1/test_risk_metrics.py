"""Candidate calibration, threshold boundaries and V6 monitor aggregation."""
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

import torch

from .monitor import Dashboard
from .monitor_stats import summarize
from .risk_metrics import contact_diagnostics, diagnostics
from . import test_monitor_precision_v3 as cards


CONFIG = dict(collision_probability=True, foothold_memory=True, spatial_toys=True, fmn_toys=True)


def row(frames=1, clearance=0.):
    data = torch.tensor([.25, .5]).expand(1, frames, 196, 2)
    labels = torch.full(data.shape[:-1], clearance)
    stats = diagnostics(data, torch.ones((1, frames), dtype=torch.bool), labels)
    return {key: value.item() for key, value in stats.items()}


def contact_row(frames=1, positive=True):
    prob = torch.full((1, frames, 4), .25)
    target = torch.full_like(prob, positive, dtype=torch.bool)
    stats = contact_diagnostics(prob, torch.ones((1, frames), dtype=torch.bool), target)
    return {key: value.item() for key, value in stats.items()}


class RiskMetrics(unittest.TestCase):
    def test_real_foot_contact_window_targets(self):
        prob = torch.tensor([[[1., .5, 0., .25], [float("nan")]*4]], requires_grad=True)
        target = torch.tensor([[[True, False, False, True], [True]*4]])
        valid = torch.tensor([[True, False]])
        stats = contact_diagnostics(prob, valid, target)
        self.assertTrue(all(t.ndim == 0 and not t.requires_grad and torch.isfinite(t) for t in stats.values()))
        self.assertEqual(stats["contact200_candidates"], 4)
        self.assertEqual(stats["contact200_invalid"], 0)
        self.assertEqual(stats["contact200_positives"], 2)
        self.assertEqual(stats["contact200_tp"], 1)
        self.assertEqual(stats["contact200_mean_prob"], 1.75/4)
        self.assertEqual(stats["contact200_brier"], (.25+.75**2)/4)
        self.assertEqual(stats["contact200_precision"], .5)
        self.assertEqual(stats["contact200_recall"], .5)
        faulty = contact_diagnostics(prob, torch.ones_like(valid), target)
        self.assertEqual(faulty["contact200_candidates"], 4)
        self.assertEqual(faulty["contact200_invalid"], 4)
        empty = contact_diagnostics(prob, torch.zeros_like(valid), target)
        self.assertTrue(all(t.item() == 0. for t in empty.values()))
        cutoff = summarize({1: {k: v.item() for k, v in empty.items()}}, CONFIG)["cutoff"]
        self.assertEqual(cutoff["contact200_candidates"], 0)
        self.assertNotIn("contact200_brier", cutoff)
        with self.assertRaisesRegex(ValueError, "four aligned"):
            contact_diagnostics(prob, valid, target.float())

    def test_dynamic_forecast_pooling_is_independent_of_geometry(self):
        rows = {1: dict(row(4), **contact_row()), 2: contact_row(3, False), 3: contact_row()}
        rows[3].pop("contact200_tp")
        view = summarize(rows, CONFIG)
        window = view["windows"]["100"]
        self.assertEqual(window["collision_candidates"], 4*196)
        self.assertEqual(window["contact200_candidates"], 16)
        self.assertEqual(window["contact200_positives"], 4)
        self.assertEqual(window["contact200_prevalence"], .25)
        self.assertEqual(window["contact200_brier"], .1875)
        self.assertEqual(window["contact200_brier_skill"], 0.)
        self.assertIsNone(window["contact200_precision"])
        self.assertNotIn("contact200_brier", view["cutoff"])

    def test_footprint_events_masking_and_probability_endpoints(self):
        values = torch.tensor([[[[0., .4], [.5, .8], [.7, 1.], [1., 1.]], [[float("nan")]*2]*4]],
                              requires_grad=True)
        labels = torch.tensor([[[-.01, 0., .009, .01], [float("nan")]*4]])
        stats = diagnostics(values, torch.tensor([[True, False]]), labels)
        self.assertTrue(all(x.ndim == 0 and not x.requires_grad and x.device == labels.device
                            and torch.isfinite(x) for x in stats.values()))
        self.assertEqual(stats["collision_candidates"], 4)
        self.assertEqual(stats["collision_invalid"], 0)
        self.assertEqual(stats["collision_positives"], 2)
        self.assertEqual(stats["margin_positives"], 3)
        self.assertEqual(stats["collision_predicted"], 3)
        self.assertAlmostEqual(stats["collision_precision"].item(), 1/3)
        self.assertEqual(stats["collision_recall"], .5)
        self.assertAlmostEqual(stats["margin_recall"].item(), 2/3)
        self.assertAlmostEqual(stats["collision_brier"].item(), (1.+.25+.49+1.)/4)
        self.assertAlmostEqual(stats["margin_brier"].item(), (.36+.04+0.+1.)/4)
        self.assertAlmostEqual(stats["collision_ece"].item(), (1.+.5+.7+1.)/4)
        self.assertEqual(stats["collision_bin0"], -1.)
        self.assertEqual(stats["collision_bin5"], -.5)
        self.assertEqual(stats["collision_bin9"], 1.)

    def test_invalid_and_empty_observations_are_not_perfect_predictions(self):
        values = torch.tensor([[[[float("nan"), 1.], [.8, .1], [-1., -1.], [1., 1.]]]])
        labels = torch.tensor([[[.01, .02, 0., float("nan")]]])
        valid = torch.tensor([[True]])
        stats = diagnostics(values, valid, labels)
        self.assertEqual(stats["collision_invalid"], 4)
        self.assertEqual(stats["collision_candidates"], 0)
        cutoff = summarize({1: {k: v.item() for k, v in stats.items()}}, CONFIG)["cutoff"]
        self.assertEqual(cutoff["collision_invalid"], 4)
        self.assertNotIn("collision_brier", cutoff)
        self.assertNotIn("collision_ece", cutoff)
        empty = diagnostics(values[:, :0], valid[:, :0], labels[:, :0])
        self.assertTrue(all(t.item() == 0 for t in empty.values()))
        with self.assertRaisesRegex(ValueError, "aligned"):
            diagnostics(values, valid, labels[..., :-1])

    def test_pooled_signed_calibration_and_uneven_counts(self):
        # The errors at p=.25 cancel only AFTER pooling all valid candidates.
        rows = {1: row(), 2: row(3, .005), 3: row()}
        rows[3].pop("collision_bin9")  # a partial TensorBoard flush
        view = summarize(rows, {"collision_probability": True})
        self.assertTrue(view["setup"]["precision_walk"])
        for window in view["windows"].values():
            self.assertEqual(window["collision_candidates"], 4*196)
            self.assertEqual(window["collision_ece"], 0.)
            self.assertEqual(window["collision_brier"], .1875)
            self.assertEqual(window["collision_brier_skill"], 0.)
            self.assertNotIn("margin_brier_skill", window)
            self.assertEqual(window["collision_mean_prob"], .25)
            self.assertEqual(window["collision_prevalence"], .25)
            self.assertEqual(window["collision_recall"], 0.)
            self.assertIsNone(window["collision_precision"])
            self.assertEqual(window["margin_prevalence"], 1.)
            self.assertEqual(window["margin_precision"], 1.)
            self.assertEqual(window["margin_recall"], 1.)
        self.assertNotIn("collision_candidates", view["cutoff"])

    def test_readback_pooled_only_over_observed_candidates(self):
        rows = {1: dict(row(), risk_memory_known=1, risk_memory_error_sum=.5),
                2: dict(row(3), risk_memory_known=299, risk_memory_error_sum=2.5),
                3: dict(row(), risk_memory_known=15)}  # partial readback
        view = summarize(rows, CONFIG)
        window = view["windows"]["100"]
        self.assertAlmostEqual(window["risk_memory_coverage"], 300/(4*196))
        self.assertAlmostEqual(window["risk_memory_brier"], .01)
        self.assertNotIn("risk_memory_brier", view["cutoff"])
        start = summarize({1: dict(row(), risk_memory_known=0, risk_memory_error_sum=0.)}, CONFIG)
        self.assertEqual(start["cutoff"]["risk_memory_coverage"], 0.)
        self.assertIsNone(start["cutoff"]["risk_memory_brier"])

    @unittest.skipUnless(shutil.which("node"), "requires Node for dashboard JavaScript")
    def test_card_and_copied_text_distinguish_geometric_overlap(self):
        data = dict(cards.ROW, **row(), **contact_row(), risk_memory_known=98, risk_memory_error_sum=.98)
        for text in cards.PrecisionMonitor().render(data, CONFIG):
            for label in ("v6 · 落足风险记忆", "重叠 Brier 分数", "重叠校准误差 ECE",
                          "几何重叠占比", "预测重叠概率均值", "净空不足预测概率均值",
                          "历史风险覆盖率", "回读重叠 Brier 分数", "200 ms 实测接触占比", "200 ms 接触 Brier 分数"):
                self.assertIn(label, text)
            self.assertNotIn("重叠查准率", text)
            self.assertNotIn("v5 ·", text)

    @unittest.skipUnless(find_spec("tensorboard"), "requires TensorBoard")
    def test_tensorboard_and_json_preserve_calibration(self):
        from torch.utils.tensorboard import SummaryWriter
        with TemporaryDirectory() as tmp:
            data = [dict(row(), **contact_row()), dict(row(3, .005), **contact_row(3, False))]
            for name in ("events", "json"):
                folder = Path(tmp, name)
                folder.mkdir()
                (folder / "config_0.json").write_text(json.dumps(CONFIG))
                if name == "events":
                    with SummaryWriter(str(folder / "tb")) as writer:
                        for i, values in enumerate(data, 1):
                            for key, value in values.items():
                                writer.add_scalar(key, value, i)
                else:
                    (folder / "metrics.jsonl").write_text("".join(
                        json.dumps(dict(iteration=i, **values))+"\n" for i, values in enumerate(data, 1)))
            runs = Dashboard([Path(tmp)]).scan()["runs"]
            self.assertEqual({r["source"] for r in runs}, {"JSONL", "TensorBoard"})
            for run in runs:
                stats = run["windows"]["100"]
                self.assertEqual(stats["collision_candidates"], 4*196)
                self.assertEqual(stats["collision_ece"], 0.)
                self.assertEqual(stats["contact200_brier"], .1875)
                self.assertEqual(run["cutoff"]["collision_ece"], .25)
                self.assertEqual(run["cutoff"]["contact200_prevalence"], 0.)
