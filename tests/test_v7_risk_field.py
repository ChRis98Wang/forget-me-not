"""Unit tests for FMN-V7-RiskField-Foothold."""

from __future__ import annotations

import pathlib
import unittest

import numpy as np
import yaml

from fmn_v7_risk.edt_risk_field import (
    RiskFieldGridSpec,
    RollingEvidenceGrid2D,
    compute_toy_edt_margin_np,
    dilate_foot_and_wheel_np,
    margin_to_soft_risk_np,
    sample_leg_risk_and_grad_np,
    sample_rear_wheel_sweep_risk_np,
)
from fmn_v7_risk.eval_unified_foothold import (
    compute_brier_and_ece,
    compute_hazard_recall,
    format_comparison_markdown,
    summarize_branch_eval,
)
from fmn_v7_risk.v7_pruning_manifest import V7PrunedPolicyCfg


class TestFMNV7RiskField(unittest.TestCase):
    def test_pruning_manifest_and_yaml(self) -> None:
        cfg = V7PrunedPolicyCfg()
        cfg.validate()
        self.assertFalse(cfg.enable_v8_hip_roll_head)
        self.assertFalse(cfg.enable_v8_seven_gate_alpha)
        self.assertFalse(cfg.enable_hard_4x7x7_footprint_safe)

        with self.assertRaises(ValueError):
            V7PrunedPolicyCfg(enable_v8_seven_gate_alpha=True).validate()

        yml = pathlib.Path(__file__).resolve().parents[1] / "configs" / "v7_risk_field_foothold.yaml"
        data = yaml.safe_load(yml.read_text(encoding="utf-8"))
        self.assertEqual(data["branch"], "feat/v7-risk-field-foothold")
        self.assertFalse(data["pruning"]["enable_v8_hip_roll_head"])
        self.assertEqual(len(data["curriculum"]["toy_counts"]), 12)

    def test_edt_soft_risk_and_anisotropic_dilation(self) -> None:
        spec = RiskFieldGridSpec()
        boxes = np.array([[0.30, 0.00, 0.04, 0.04, 0.05]], dtype=np.float32)
        margin = compute_toy_edt_margin_np(boxes, spec)
        self.assertEqual(margin.shape, (32, 24))
        p_toy = margin_to_soft_risk_np(margin, spec.edt_r0_m, spec.edt_sigma_m)
        p_front, p_rear = dilate_foot_and_wheel_np(p_toy, spec)
        self.assertGreater(float(p_rear.sum()), float(p_front.sum()))
        self.assertGreaterEqual(float(p_front.sum()), float(p_toy.sum()))

    def test_12d_leg_gradient_points_toward_toy_and_rear_sweep(self) -> None:
        spec = RiskFieldGridSpec()
        boxes = np.array([[0.30, 0.00, 0.04, 0.04, 0.05]], dtype=np.float32)
        p_toy = margin_to_soft_risk_np(compute_toy_edt_margin_np(boxes, spec))
        p_front, p_rear = dilate_foot_and_wheel_np(p_toy, spec)

        legs = np.array(
            [[0.30, 0.12], [0.30, -0.12], [0.16, 0.00], [0.16, -0.30]],
            dtype=np.float32,
        )
        feat = sample_leg_risk_and_grad_np(p_front, p_rear, legs, spec)
        self.assertEqual(feat.shape, (12,))
        self.assertLess(feat[2], 0.0)
        self.assertGreater(feat[5], 0.0)

        sweep = sample_rear_wheel_sweep_risk_np(
            p_rear,
            rear_xy_local=np.array([[0.12, 0.00], [0.12, -0.35]], dtype=np.float32),
            base_vel_xy_local=np.array([1.0, 0.0], dtype=np.float32),
            horizons_s=(0.04, 0.12),
            spec=spec,
        )
        self.assertGreater(sweep[0, 1], sweep[0, 0])
        self.assertLess(sweep[1, 1], 0.1)

    def test_rolling_evidence_grid_se2_warp_and_ttl(self) -> None:
        spec = RiskFieldGridSpec(ttl_s=0.10)
        eg = RollingEvidenceGrid2D(spec)
        eg.write_dense_tof_points(np.array([[0.50, 0.00, 0.06]], dtype=np.float32))
        self.assertGreater(eg.grid[3].sum(), 0.0)

        eg.warp_se2(dx=0.08, dy=0.0, dyaw=0.0, dt=0.02)
        gx, _ = spec.cell_centers_local()
        peak_x = float(gx[np.unravel_index(np.argmax(eg.grid[0]), eg.grid[0].shape)])
        self.assertLess(peak_x, 0.48)

        for _ in range(6):
            eg.warp_se2(dx=0.0, dy=0.0, dyaw=0.0, dt=0.02)
        self.assertEqual(float(eg.grid[3].sum()), 0.0)

    def test_unified_eval_metrics(self) -> None:
        pred = np.array([0.9, 0.8, 0.1, 0.05], dtype=np.float32)
        gt = np.array([1.0, 0.9, 0.1, 0.0], dtype=np.float32)
        brier, ece = compute_brier_and_ece(pred, gt)
        self.assertLess(brier, 0.01)
        self.assertLess(ece, 0.15)
        self.assertEqual(compute_hazard_recall(pred, gt), 1.0)

        summary = summarize_branch_eval(
            branch_name="feat/v7-risk-field-foothold",
            toy_count=64,
            reached=np.array([True, True, True, False]),
            collision_events=np.array([0, 1, 3, 2]),
            peak_forces_n=np.array([0.0, 18.0, 45.0, 70.0]),
            pred_field=pred,
            gt_field=gt,
            margin_m=np.array([0.01, 0.04, 0.08, 0.15]),
            rear_recall_by_drift={"0cm": 0.96, "2cm": 0.94, "5cm": 0.91},
        )
        self.assertAlmostEqual(summary.arrival_rate, 0.75)
        self.assertAlmostEqual(summary.light_touch_rate, 0.50)
        self.assertAlmostEqual(summary.zero_collision_rate, 0.25)
        md = format_comparison_markdown([summary])
        self.assertIn("feat/v7-risk-field-foothold", md)
        self.assertIn("91.0%", md)


if __name__ == "__main__":
    unittest.main()
