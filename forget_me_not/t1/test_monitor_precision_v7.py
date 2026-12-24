"""V7 dashboard and text reports on matched exposures."""
import shutil
import unittest

from . import test_monitor_precision_v3 as cards
from .monitor_stats import summarize


CONFIG = dict(toy_objective="omni_footprint_v7", dynamic_footholds=True, collision_probability=True,
              foothold_memory=True, spatial_toys=True)
GRIDS = ("grid_out_front", "grid_back_front", "grid_out_rear", "grid_back_rear")


def rollout(samples, hits, fixed, path_hits):
    row = dict(cards.ROW, grid_wheel_path_hits=path_hits, first_warning_hits=hits,
               first_warning_events=samples, return_steps=samples, return_target_vx_sum=-.2*samples,
               return_vx_sum=-.1, return_segments=3, return_wins=1, return_timeouts=1,
               return_dirty_arrivals=1, return_falls=0, return_outside=0, toy_wheel_sweep_bonus=.02,
               wheel_sweep_candidates=14, wheel_sweep_invalid=0, wheel_sweep_tp=3, wheel_sweep_predicted=6,
               wheel_sweep_positives=7, wheel_sweep_brier=.25, wheel_sweep_mean_prob=.5, wheel_sweep_loss=.05)
    for prefix in GRIDS:
        row[prefix + "_samples"] = samples
        row[prefix + "_hits"] = hits
        row[prefix + "_fixed"] = fixed
    return row


class DynamicMonitor(unittest.TestCase):
    def test_pool_exposures_and_signed_steps_during_tensorboard_flush(self):
        small = rollout(2, 1, 1, 3)
        large = dict(rollout(8, 5, 2, 5), rollout_samples=384, toy_wheel_sweep_bonus=.04,
                     wheel_sweep_candidates=42, wheel_sweep_brier=.125, wheel_sweep_predicted=9,
                     wheel_sweep_tp=9, wheel_sweep_positives=21, return_vx_sum=.4)
        partial = dict(grid_out_front_samples=1000, grid_out_front_hits=999, grid_wheel_path_hits=11,
                       grid_out_rear_samples=20, return_steps=2000, return_target_vx_sum=-400,
                       first_warning_events=300, return_falls=3, wheel_sweep_candidates=1000)
        view = summarize({1: small, 2: large, 3: partial}, {"dynamic_footholds": True})
        self.assertTrue(view["setup"]["precision_walk"])
        for stats in view["windows"].values():
            for prefix in GRIDS:
                self.assertEqual(stats[prefix + "_samples"], 10)
                self.assertEqual(stats[prefix + "_coverage"], .6)
                self.assertEqual(stats[prefix + "_fixed_coverage"], .3)
            self.assertEqual(stats["grid_wheel_path_coverage"], .4)
            self.assertEqual(stats["grid_wheel_path_samples"], 20)
            self.assertEqual(stats["first_warning_recall"], .6)
            self.assertEqual(stats["wheel_sweep_candidates"], 56)
            self.assertEqual(stats["wheel_sweep_brier"], .15625)
            self.assertEqual(stats["wheel_sweep_brier_skill"], .375)
            self.assertEqual(stats["wheel_sweep_recall"], 12/28)
            self.assertEqual(stats["wheel_sweep_precision"], 12/15)
            self.assertAlmostEqual(stats["toy_wheel_sweep_bonus"], .035)
            self.assertEqual(stats["return_steps"], 10)
            self.assertEqual(stats["return_target_vx"], -.2)
            self.assertAlmostEqual(stats["return_vx"], .03)
            self.assertEqual((stats["return_dirty_arrivals"], stats["return_timeouts"], stats["return_falls"]),
                             (2, 2, 0))
        for key in ("return_target_vx", "first_warning_recall", "return_falls", "grid_wheel_path_coverage",
                    "grid_out_front_samples", "grid_out_rear_samples", "wheel_sweep_candidates"):
            self.assertNotIn(key, view["cutoff"])

    def test_no_exposure_is_unknown(self):
        row = dict(rollout(0, 0, 0, 0), return_segments=0, return_wins=0, return_vx_sum=0.,
                   return_dirty_arrivals=0, return_timeouts=0)
        for config in ({"toy_objective": "omni_footprint_v7"}, {"env": {"walk_reward_v7": True}}):
            view = summarize({1: row}, config)
            self.assertTrue(view["setup"]["dynamic_footholds"])
            for key in ("grid_back_rear_coverage", "grid_out_front_fixed_coverage", "grid_wheel_path_coverage",
                        "first_warning_recall", "return_segment_rate", "return_vx", "return_target_vx"):
                self.assertIsNone(view["cutoff"][key])

    @unittest.skipUnless(shutil.which("node"), "requires Node for dashboard JavaScript")
    def test_v7_dashboard_and_copied_text(self):
        card, report = cards.PrecisionMonitor().render(rollout(2, 1, 1, 3), CONFIG)
        for text in (card, report):
            for label in ("全向精准落足 v7", "非倒走段前足落地动态网格覆盖率", "倒走段后轮支撑固定网格覆盖率",
                          "后轮轨迹覆盖率", "首碰前预警召回率", "轮迹风险 Brier 分数", "轮迹风险查准率",
                          "后轮轨迹净空改善加分", "倒走实测均速 vx", "倒走超时", "倒走摔倒", "倒走出界", "倒走碰撞到达"):
                self.assertIn(label, text)
            self.assertNotIn("v6 ·", text)
        for item in ("倒走目标均速 vx -0.200 m/s", "倒走实测均速 vx -0.050 m/s", "首碰前预警召回率 50.0%",
                     "两类路段后轮轨迹覆盖率 75.0%", "轮迹风险 Brier 分数 0.250000"):
            self.assertEqual(report.count(item), 2)
