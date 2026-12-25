"""Unit tests for LoNG-Toy-T1-v0 layout, deploy physical DR, V25 visual DR, rewards, and curriculum."""

from __future__ import annotations

import math
import pathlib
import unittest

import numpy as np
import yaml

from long_t1.isaac.mdp.toy_curriculums import ToyCurriculum
from long_t1.isaac.mdp.toy_dr import (
    DeployPhysicalDRCfg,
    V25VisualDRCfg,
    apply_v25_depth_corruption_np,
    layout_env_seed,
    sample_physical_dr,
    sample_push_wrench,
    sample_v25_visual_dr,
    tier_for_toy_count,
)
from long_t1.isaac.mdp.toy_rewards import (
    ToyRewardCfg,
    compute_proximity_penalty_np,
    compute_route_guard_np,
    update_collision_debouncer_np,
)
from long_t1.isaac.toy_world import (
    MAX_TOY_BOXES,
    TOY_COUNTS,
    TOY_SCENES,
    ToyFieldSpec,
    sample_fan_goal_np,
    toy_courses,
    toy_layout,
)


class TestToyWorld(unittest.TestCase):
    def test_12_level_courses_shape_and_bounds(self) -> None:
        spec = ToyFieldSpec()
        offsets, boxes, count = toy_courses("curriculum", seed=2026, spec=spec)
        self.assertEqual(count, 12)
        self.assertEqual(offsets.shape, (12,))
        self.assertEqual(boxes.shape, (12, MAX_TOY_BOXES, 5))

        for lvl, expected in enumerate(TOY_COUNTS):
            active = boxes[lvl][boxes[lvl, :, 4] > 0.0]
            self.assertEqual(len(active), expected)
            self.assertTrue(np.all(active[:, 4] >= spec.height_min - 1e-6))
            self.assertTrue(np.all(active[:, 4] <= spec.height_max + 1e-6))
            # Check start/goal clearance
            start_dist = np.hypot(active[:, 0], active[:, 1])
            goal_dist = np.hypot(active[:, 0] - spec.goal_x, active[:, 1])
            self.assertTrue(np.all(start_dist >= spec.start_clear_radius - 0.15))
            self.assertTrue(np.all(goal_dist >= spec.goal_clear_radius - 0.15))

    def test_layout_determinism_and_fan_goal(self) -> None:
        b1 = toy_layout(32, seed=42)
        b2 = toy_layout(32, seed=42)
        np.testing.assert_array_equal(b1, b2)

        rng = np.random.default_rng(7)
        goals = sample_fan_goal_np(256, rng)
        self.assertEqual(goals.shape, (256, 3))
        self.assertTrue(np.allclose(goals[:, 0], 3.27))
        self.assertTrue(np.all(np.abs(goals[:, 1]) <= 0.40 + 1e-6))


class TestDomainRandomization(unittest.TestCase):
    def test_progressive_dr_tiers(self) -> None:
        self.assertEqual(tier_for_toy_count(4).phys_full_prob, 0.20)
        self.assertEqual(tier_for_toy_count(8).vision_heavy_prob, 0.30)
        self.assertEqual(tier_for_toy_count(16).phys_full_prob, 0.40)
        self.assertEqual(tier_for_toy_count(32).vision_heavy_prob, 0.70)
        self.assertEqual(tier_for_toy_count(48).timeout_s, 18.0)
        self.assertEqual(tier_for_toy_count(96).phys_full_prob, 0.75)

    def test_deploy_physical_dr_ranges(self) -> None:
        cfg = DeployPhysicalDRCfg()
        rng = np.random.default_rng(123)
        dr = sample_physical_dr(512, toy_count=64, rng=rng, cfg=cfg, progressive_dr=True)
        self.assertTrue(np.all((dr["sliding_friction"] >= 0.30 - 1e-5) & (dr["sliding_friction"] <= 1.50 + 1e-5)))
        self.assertTrue(np.all((dr["kp_scale"] >= 0.80 - 1e-5) & (dr["kp_scale"] <= 1.20 + 1e-5)))
        self.assertTrue(np.all(np.abs(dr["waypoint_xy_bias_m"]) <= 0.02 + 1e-6))

        forces, torques = sample_push_wrench(512, dr["strength"], rng, cfg)
        self.assertEqual(forces.shape, (512, 3))
        self.assertEqual(torques.shape, (512, 3))
        self.assertTrue(np.all(np.abs(forces[:, :2]) <= 15.0 + 1e-5))
        self.assertTrue(np.all((forces[:, 2] >= -1e-5) & (forces[:, 2] <= 25.0 + 1e-5)))

    def test_v25_visual_dr_and_corruption(self) -> None:
        cfg = V25VisualDRCfg()
        env_ids = np.arange(16)
        steps = np.full(16, 30000, dtype=np.int64)
        p = sample_v25_visual_dr(env_ids, toy_count=64, layout_seed=2026, env_control_steps=steps, cfg=cfg)
        self.assertEqual(layout_env_seed(2026, 3), (2026 << 32) + 3)
        self.assertTrue(np.all(np.abs(p["extrinsic_xyz_m"]) <= 0.003 + 1e-6))
        self.assertTrue(np.all((p["delay_steps"] >= 2) & (p["delay_steps"] <= 6)))

        depth = np.full((16, 42, 72), 1.5, dtype=np.float32)
        out = apply_v25_depth_corruption_np(depth, p, np.random.default_rng(9))
        self.assertEqual(out.shape, depth.shape)
        self.assertTrue(np.isnan(out).any())
        valid = out[np.isfinite(out)]
        self.assertTrue(np.all((valid >= 0.25) & (valid <= 5.0)))


class TestRewardsAndCurriculum(unittest.TestCase):
    def test_collision_debouncer_20ms(self) -> None:
        in_c = np.array([False])
        clear = np.array([0.0], dtype=np.float32)
        peak = np.array([0.0], dtype=np.float32)

        # Hit 10 N -> triggers new event
        ev1, ld1, _, in_c, clear, peak = update_collision_debouncer_np(
            np.array([10.0], dtype=np.float32), in_c, clear, peak, dt=0.01
        )
        self.assertTrue(ev1[0])
        self.assertAlmostEqual(float(ld1[0]), math.log1p(10.0), places=5)

        # Brief 10 ms release (< 20 ms debounce) -> still in_contact, re-hit is NOT new event
        _, _, _, in_c, clear, peak = update_collision_debouncer_np(
            np.array([0.0], dtype=np.float32), in_c, clear, peak, dt=0.01
        )
        self.assertTrue(in_c[0])
        ev2, _, _, in_c, clear, peak = update_collision_debouncer_np(
            np.array([12.0], dtype=np.float32), in_c, clear, peak, dt=0.01
        )
        self.assertFalse(ev2[0])

        # 20 ms clear -> resets contact; next hit triggers new event
        _, _, _, in_c, clear, peak = update_collision_debouncer_np(
            np.array([0.0], dtype=np.float32), in_c, clear, peak, dt=0.02
        )
        self.assertFalse(in_c[0])
        ev3, _, _, _, _, _ = update_collision_debouncer_np(
            np.array([5.0], dtype=np.float32), in_c, clear, peak, dt=0.02
        )
        self.assertTrue(ev3[0])

    def test_proximity_and_route_guard(self) -> None:
        self.assertTrue(ToyRewardCfg().route_guard_enabled)
        prox = compute_proximity_penalty_np(np.array([0.30, 0.15, 0.04], dtype=np.float32))
        self.assertAlmostEqual(float(prox[0]), 0.0, places=5)
        self.assertAlmostEqual(float(prox[1]), 0.5, places=5)
        self.assertAlmostEqual(float(prox[2]), 1.0, places=5)

        guard = compute_route_guard_np(
            np.array([0.10, 0.30, 0.20], dtype=np.float32),
            np.array([0.05, 0.15, 0.40], dtype=np.float32),
        )
        self.assertAlmostEqual(float(guard[0]), 0.0, places=5)
        self.assertAlmostEqual(float(guard[1]), -0.12, places=5)
        self.assertAlmostEqual(float(guard[2]), 0.12, places=5)

    def test_curriculum_two_window_promotion(self) -> None:
        cur = ToyCurriculum(start_level=0, min_window_episodes=10, consecutive_promote=2)
        for _ in range(10):
            cur.record(reached=True, light_touch_ok=True)
        self.assertEqual(cur.level, 0)  # Needs 2 consecutive windows
        for _ in range(10):
            cur.record(reached=True, light_touch_ok=True)
        self.assertEqual(cur.level, 1)

    def test_yaml_config_loads(self) -> None:
        cfg_path = pathlib.Path(__file__).resolve().parents[1] / "configs" / "toy_isaac.yaml"
        with cfg_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        self.assertEqual(data["task"]["id"], "LoNG-Toy-T1-v0")
        self.assertEqual(len(data["curriculum"]["toy_counts"]), 12)
        self.assertEqual(data["scene"]["njmax"], 400)
        self.assertTrue(data["reward"]["route_guard_enabled"])
        self.assertAlmostEqual(data["grid"]["resolution_m"], 0.03, places=6)
        self.assertEqual(data["grid"]["shape"], [40, 30])
        self.assertAlmostEqual(data["grid"]["x_bounds_m"][1] - data["grid"]["x_bounds_m"][0], 1.20, places=6)
        self.assertAlmostEqual(data["grid"]["y_bounds_m"][1] - data["grid"]["y_bounds_m"][0], 0.90, places=6)
        self.assertAlmostEqual(data["decoder"]["edge_threshold_m"], 0.015, places=6)


class TestLoNGRiskFieldAndUnifiedEval(unittest.TestCase):
    def test_dual_channel_edt_dilation_and_12d_grad(self) -> None:
        from long_t1.isaac.toy_risk_field import (
            LoNGRiskGridSpec,
            compute_foothold_edt_shaping_np,
            compute_long_edt_target_np,
            dilate_long_foot_wheel_np,
            sample_long_12d_risk_grad_np,
        )

        spec = LoNGRiskGridSpec()
        boxes = np.array([[0.30, 0.00, 0.04, 0.04, 0.05]], dtype=np.float32)
        margin, p_toy = compute_long_edt_target_np(boxes, spec)
        self.assertEqual(p_toy.shape, (40, 30))
        p_front, p_rear = dilate_long_foot_wheel_np(p_toy, spec)
        self.assertGreater(float(p_rear.sum()), float(p_front.sum()))

        legs = np.array([[0.30, 0.12], [0.30, -0.12], [0.05, 0.00], [0.05, -0.30]], dtype=np.float32)
        feat = sample_long_12d_risk_grad_np(p_front, p_rear, legs, spec)
        self.assertEqual(feat.shape, (12,))
        self.assertLess(feat[2], 0.0)
        self.assertGreater(feat[5], 0.0)

        risk_on_toy = compute_foothold_edt_shaping_np(
            p_front, p_rear, np.array([[0.30, 0.00], [0.30, 0.00], [0.30, 0.00], [0.30, 0.00]]), np.ones(4), spec
        )
        risk_clear = compute_foothold_edt_shaping_np(
            p_front, p_rear, np.array([[0.30, 0.35], [0.30, -0.35], [-0.20, 0.35], [-0.20, -0.35]]), np.ones(4), spec
        )
        self.assertGreater(risk_on_toy, 0.8)
        self.assertLess(risk_clear, 0.05)

    def test_unified_eval_comparison(self) -> None:
        from long_t1.isaac.eval_unified_foothold import format_comparison_markdown, summarize_branch_eval

        s = summarize_branch_eval(
            branch_name="feat/long-risk-foothold",
            toy_count=64,
            reached=np.array([True, True, True, True]),
            collision_events=np.array([0, 0, 1, 2]),
            peak_forces_n=np.array([0.0, 0.0, 12.0, 28.0]),
            pred_field=np.array([0.95, 0.1]),
            gt_field=np.array([1.0, 0.0]),
            margin_m=np.array([0.01, 0.12]),
            rear_recall_by_drift={"0cm": 0.97, "2cm": 0.95, "5cm": 0.93},
        )
        self.assertAlmostEqual(s.light_touch_rate, 1.0)
        self.assertAlmostEqual(s.zero_collision_rate, 0.5)
        self.assertIn("feat/long-risk-foothold", format_comparison_markdown([s]))


if __name__ == "__main__":
    unittest.main()
