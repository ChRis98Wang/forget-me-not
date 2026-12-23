"""Segment-oriented reporting for the rolling planar toy task."""
import json
from pathlib import Path
import shutil
import subprocess
import unittest

from .monitor_stats import summarize


class PrecisionMonitorTests(unittest.TestCase):
    config = dict(challenge="toys", fmn_toys=True, command_mode="waypoint", precision_walk=True)
    rows = {
        1: dict(episodes=0, front_landings=10, front_unsafe=5, rear_hits=3, distance_m=1.25,
                clean_distance_m=.2, clearance_loss=.05, clearance_mae_mm=6., speed_cap_mps=.35,
                mean_target_speed_mps=.26, mean_measured_speed_mps=.21),
        2: dict(episodes=10, arrivals=9, successes=6, outside=1, level=5, toy_count=16,
                front_landings=90, front_unsafe=2, rear_hits=2, distance_m=18.75,
                in_fov_segments=4, in_fov_wins=3, out_of_fov_segments=6, out_of_fov_wins=3,
                walk_resets=1, goal_outside_fov_rate=.4, clearance_risk_recall=.55,
                clean_distance_m=1.4, clearance_loss=.01, clearance_mae_mm=2., speed_cap_mps=.5,
                mean_target_speed_mps=.46, mean_measured_speed_mps=.41),
    }

    def test_window_with_unfinished_segments_and_partial_tensorboard_row(self):
        view = summarize(self.rows, self.config)
        self.assertTrue(view["setup"]["precision_walk"])
        for window in view["windows"].values():
            self.assertEqual(window["success_rate"], .6)
            self.assertEqual(window["arrival_rate"], .9)
            self.assertEqual(window["in_fov_rate"], .75)
            self.assertEqual(window["out_of_fov_rate"], .5)
            self.assertEqual(window["dirty_arrivals"], 3)
            self.assertEqual(window["front_unsafe_per_100"], 7)
            self.assertEqual(window["rear_hits_per_10m"], 2.5)
            self.assertEqual(window["distance_m"], 20.)
            self.assertAlmostEqual(window["clean_distance_m"], .8)
            self.assertAlmostEqual(window["mean_target_speed_mps"], .36)
            self.assertAlmostEqual(window["mean_measured_speed_mps"], .31)
            self.assertAlmostEqual(window["clearance_loss"], .03)
            self.assertEqual(window["clearance_mae_mm"], 4.)
            self.assertEqual(window["speed_cap_mps"], .5)
            self.assertEqual(window["walk_resets"], 1)
            self.assertEqual(window["goal_outside_fov_rate"], .4)
            self.assertEqual(window["clearance_risk_recall"], .55)
        self.assertAlmostEqual(view["cutoff"]["front_unsafe_per_100"], 200/90)
        self.assertAlmostEqual(view["cutoff"]["rear_hits_per_10m"], 20/18.75)
        partial = summarize({**self.rows, 3: dict(front_landings=200, rear_hits=4)}, self.config)
        self.assertEqual(partial["windows"]["100"]["front_unsafe_per_100"], 7)
        self.assertEqual(partial["windows"]["100"]["rear_hits_per_10m"], 2.5)
        self.assertNotIn("speed_cap_mps", partial["cutoff"])
        self.assertNotIn("front_unsafe_per_100", partial["cutoff"])

    def test_wall_rate_charges_early_stops_and_budget_pressure(self):
        cfg = dict(self.config, toy_objective="omni_footprint_v2")
        good = dict(stable_batch=1, walk_standard_load=1, rollout_samples=32768, ppo_planned_steps=8,
                    ppo_steps=8, kl_stop=0, numeric_reset=0, epa_reset=0, wall_iteration_s=2.,
                    cuda_budget_mib=20480, effective_budget_mib=20480, device_sample_max_mib=17920,
                    device_peak_estimate_mib=18432, budget_risk=0, budget_exceeded=0, budget_downshift=0)
        rows = {1: dict(good, stable_batch=0), 2: good, 3: dict(good, ppo_steps=1, kl_stop=1, wall_iteration_s=1.),
                4: dict(good, budget_risk=1, device_peak_estimate_mib=21150, budget_downshift=1),
                5: dict(good, numeric_reset=1), 6: dict(good, effective_budget_mib=16384),
                7: dict(good, walk_standard_load=0), 8: dict(good, wall_iteration_s=1.)}
        view = summarize(rows, cfg)
        w = view["windows"]["20"]
        self.assertEqual((w["walk_measured_rows"], w["walk_full_rows"]), (5, 2))
        self.assertEqual(w["walk_full_samples_per_s"], 2*32768/8)
        self.assertEqual((w["budget_risk"], w["budget_downshift"], w["budget_exceeded"]), (1, 1, 0))
        self.assertEqual((w["device_sample_max_mib"], w["device_peak_estimate_mib"]), (17920, 21150))
        self.assertEqual(view["cutoff"]["walk_full_samples_per_s"], 32768)
        self.assertEqual(view["setup"]["toy_objective"], "omni_footprint_v2")
        del rows[8]["numeric_reset"]
        self.assertNotIn("walk_measured_rows", summarize(rows, cfg)["cutoff"])

    def test_stationary_and_missing_values(self):
        cfg = dict(env=self.config)
        rows = {1: dict(episodes=0, rear_hits=1, distance_m=0., front_landings=0, front_unsafe=0)}
        view = summarize(rows, cfg)
        self.assertTrue(view["setup"]["precision_walk"])
        self.assertIsNone(view["cutoff"]["front_unsafe_per_100"])
        self.assertIsNone(view["cutoff"]["rear_hits_per_10m"])
        self.assertIsNone(view["windows"]["20"]["success_rate"])
        rows[2] = dict(rear_hits=0, distance_m=20.)
        self.assertEqual(summarize(rows, cfg)["windows"]["20"]["rear_hits_per_10m"], .5)
        self.assertNotIn("rear_hits_per_10m", summarize(rows, {"challenge": "toys"})["cutoff"])

    @unittest.skipUnless(shutil.which("node"), "Node.js is optional")
    def test_dashboard_and_text_report_use_segments_only_for_precision(self):
        page = Path(__file__).with_name("monitor.html").read_text()
        script = page.split("<script>")[1].split("$('refresh').innerHTML=")[0]
        fixture = dict(summarize(self.rows, self.config), id="p", name="p", status="fresh",
                       source="JSONL", device=dict(label="GPU 1"))
        script += """
const fieldsById = {};
const document = {getElementById(id) {return fieldsById[id] ??= {style:{setProperty(){}}};}};
const run = """ + json.dumps(fixture) + """;
details(run);
console.log([reportBody(run,100),card(run),$('metrics').innerHTML,$('details').innerHTML].join(' '));
run.setup.precision_walk=false;
console.log('---legacy---'+reportBody(run,100));
"""
        output = subprocess.run(["node"], input=script, capture_output=True, text=True, check=True)
        precision, legacy = output.stdout.split("---legacy---")
        for term in ("全向精准落足", "无碰撞段通过率", "后轮碰撞 / 10 m 2.50", "实测平移速度",
                     "目标平移速度", "前足不安全落地 / 百次 7.00", "净空预测 MAE"):
            self.assertIn(term, precision)
        for term in ("回程", "回家", "往返", "单向", "结束回合"):
            self.assertNotIn(term, precision)
        self.assertIn("玩具往返", legacy)
        self.assertNotIn("全向精准落足", legacy)
