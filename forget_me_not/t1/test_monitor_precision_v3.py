"""Continuous waypoint diagnostics in live rows and copied reports."""
from importlib.util import find_spec
import json
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from .monitor import Dashboard, PAGE
from .monitor_stats import summarize


CONFIG = dict(challenge="toys", command_mode="waypoint", fmn_toys=True,
              toy_objective="omni_footprint_v3")
ROW = dict(episodes=4, successes=1, arrivals=3, level=0, samples_per_s=999,
           first_front=1, first_rear=1, first_body=1, toy_first_hits=2,
           toy_first_out_wait_hits=2, toy_first_back_hits=0, toy_clean_progress=.2,
           toy_near_cost=.1, toy_clean_gate=.001, toy_occ_front_recall=0.,
           toy_occ_front_positive_rate=.4, toy_occ_front_pred_rate=0.,
           toy_occ_near_positive_rate=.3, toy_occ_near_pred_rate=.05,
           uwb_age_ms=100., uwb_error_mm=40., rollout_samples=128,
           front_landings=10, front_unsafe=1, rear_hits=1, distance_m=5.,
           in_fov_wins=1, in_fov_segments=2, out_of_fov_wins=0, out_of_fov_segments=2,
           clearance_mae_mm=8., clearance_risk_recall=.25, clearance_risk_precision=.5)


class PrecisionMonitor(unittest.TestCase):
    def test_distinguish_walk_from_legacy_corridor(self):
        for version in (1, 2, 3, 4):
            view = summarize({}, dict(toy_objective=f"omni_footprint_v{version}"))
            self.assertTrue(view["setup"]["precision_walk"])
        self.assertTrue(summarize({1: {"walk_resets": 0}}, {})["setup"]["precision_walk"])
        corridor = summarize({}, dict(CONFIG, toy_objective="footprint_v3"))
        self.assertFalse(corridor["setup"].get("precision_walk"))

    def test_pool_exposure_and_keep_empty_updates(self):
        other = dict(episodes=0, first_front=2, front_landings=90, front_unsafe=4,
                     rear_hits=2, distance_m=0., uwb_age_ms=70., rollout_samples=256)
        view = summarize({1: ROW, 2: other}, CONFIG)
        stats = view["windows"]["100"]
        self.assertEqual((stats["success_rate"], stats["dirty_arrivals"]), (.25, 2))
        self.assertEqual((stats["front_unsafe_per_100"], stats["rear_hits_per_10m"]), (5., 6.))
        self.assertEqual((stats["uwb_age_ms"], stats["uwb_error_mm"]), (80., 40.))
        self.assertEqual(stats["first_front"], 3)
        self.assertEqual(view["cutoff"]["first_front"], 2)
        self.assertNotIn("uwb_error_mm", view["cutoff"])
        self.assertIsNone(view["cutoff"]["rear_hits_per_10m"])

    def test_v4_cohorts_and_step_weighting(self):
        cfg = dict(toy_objective="omni_footprint_v4")
        rows = {
            1: dict(episodes=3, successes=1, practice_segments=1, practice_wins=1,
                    return_segments=2, return_wins=0, toy_adjustment=.1, toy_shuffle_cost=.03,
                    rollout_samples=128),
            2: dict(episodes=17, successes=5, practice_segments=9, practice_wins=1,
                    return_segments=8, return_wins=4, toy_adjustment=.4, toy_rush_cost=.12,
                    rollout_samples=256, aux_head_lr=.001),
            3: dict(episodes=0, practice_segments=20, return_wins=5, toy_shuffle_cost=0.,
                    rollout_samples=256),  # TensorBoard is still flushing these counters.
        }
        view = summarize(rows, cfg)
        for w in view["windows"].values():
            self.assertEqual((w["practice_segments"], w["practice_wins"], w["practice_rate"]), (10, 2, .2))
            self.assertEqual((w["return_segments"], w["return_wins"], w["return_segment_rate"]), (10, 4, .4))
            self.assertIsNone(w["return_rate"])
            self.assertAlmostEqual(w["toy_adjustment"], .3)
            self.assertAlmostEqual(w["toy_rush_cost"], .12)
            self.assertAlmostEqual(w["toy_shuffle_cost"], .01)
            self.assertAlmostEqual(w["aux_head_lr"], .001)
        for k in ("practice_segments", "return_wins", "toy_adjustment", "toy_rush_cost", "aux_head_lr"):
            self.assertNotIn(k, view["cutoff"])
        empty = summarize({1: dict(return_segments=0, return_wins=0)}, cfg)["cutoff"]
        self.assertIsNone(empty["return_segment_rate"])
        self.assertNotIn("practice_rate", empty)

    @unittest.skipUnless(find_spec("tensorboard") and find_spec("torch"), "requires TensorBoard and Torch")
    def test_tensorboard_matches_json(self):
        from torch.utils.tensorboard import SummaryWriter
        with TemporaryDirectory() as tmp:
            for name in ("events", "json"):
                folder = Path(tmp, name)
                folder.mkdir()
                (folder / "config_0.json").write_text(json.dumps(CONFIG))
                if name == "events":
                    with SummaryWriter(str(folder / "tb")) as writer:
                        for key, value in ROW.items():
                            writer.add_scalar(key, value, 1)
                else:
                    (folder / "metrics.jsonl").write_text(json.dumps(dict(iteration=1, **ROW)) + "\n")
            runs = Dashboard([Path(tmp)]).scan()["runs"]
            self.assertEqual({r["source"] for r in runs}, {"JSONL", "TensorBoard"})
            for run in runs:
                for stats in (run["windows"]["100"], run["cutoff"]):
                    for key in ("uwb_age_ms", "first_body", "toy_clean_progress", "toy_occ_near_pred_rate"):
                        self.assertAlmostEqual(stats[key], ROW[key])

    def render(self, row, config):
        run = dict(summarize({1: row}, config), name="walk", source="JSONL", status="fresh",
                   device={"label": "GPU 0"}, id="walk")
        # Load the dashboard functions without starting the browser polling loop.
        script = PAGE.read_text(encoding="utf-8").split("<script>")[1].split("$('refresh').innerHTML=")[0]
        script += """
const elements = {};
const document = {getElementById: id => elements[id] ||= {style:{setProperty(){}}}};
const run = JSON.parse(require('fs').readFileSync(0, 'utf8'));
details(run);
console.log(JSON.stringify([elements.details.innerHTML+elements.metrics.innerHTML,reportBody(run,100)]));
"""
        result = subprocess.run(["node", "-e", script], input=json.dumps(run), text=True,
                                capture_output=True, check=True)
        return json.loads(result.stdout)

    @unittest.skipUnless(shutil.which("node"), "requires Node for dashboard JavaScript")
    def test_v5_known_and_abstaining_legs(self):
        cfg = dict(toy_objective="omni_footprint_v4", spatial_toys=True, foothold_memory=True)
        row = dict(ROW, foothold_hits=3, foothold_recommendations=4, foothold_known=122,
                   foothold_queries=196, foothold_risks=0, foothold_detected=0)
        rows = {1: row, 2: dict(ROW, foothold_hits=1, foothold_recommendations=1),
                3: dict(ROW, foothold_hits=7)}
        window = summarize(rows, cfg)["windows"]["100"]
        self.assertEqual(window["foothold_top1"], .8)
        self.assertIsNone(window["foothold_risk_recall"])
        for text in self.render(row, cfg):
            self.assertIn("v5 · 落足记忆", text)
            self.assertIn("各足首选点净空达标率", text)
            self.assertNotIn("记忆风险召回率", text)

    @unittest.skipUnless(shutil.which("node"), "requires Node for dashboard JavaScript")
    def test_v4_segment_labels_and_partial_rows(self):
        cfg = dict(toy_objective="omni_footprint_v4")
        row = dict(ROW, episodes=7, successes=3, practice_segments=5, practice_wins=2, return_segments=2,
                   return_wins=1, toy_adjustment=.02, toy_shuffle_cost=.006, toy_rush_cost=.009,
                   aux_head_lr=.001, tof_relief_recall=.8)
        card, report = self.render(row, cfg)
        for text in (card, report):
            for label in ("全向精准落足 v4", "全向航点逐段结算", "前足练习段无碰通过率", "记忆倒走段无碰通过率",
                          "足轮净空改善加分", "近障超速扣分", "碎步扣分", "占用与净空头", "几何召回率"):
                self.assertIn(label, text)
            self.assertNotIn("往返", text)
        self.assertIn("前足练习段无碰通过率 40.0%", report)
        self.assertIn("记忆倒走段无碰通过率 50.0%", report)
        self.assertIn("倒走段成功 / 结算 1 / 2", report)
        for text in self.render(dict(ROW, practice_segments=1), dict(spatial_toys=True)):
            self.assertIn("全向精准落足 v4", text)
            self.assertNotIn("前足练习段无碰通过率", text)
            self.assertNotIn("碎步扣分", text)

    @unittest.skipUnless(shutil.which("node"), "requires Node for dashboard JavaScript")
    def test_visible_metrics_and_report_use_segment_labels(self):
        card, report = self.render(ROW, CONFIG)
        for text in (card, report):
            for name in ("全向精准落足 v3", "连续五维航点", "无碰撞段通过率", "前足首碰",
                         "UWB 数据年龄均值", "无碰推进加分", "落点风险召回率", "前方预测正格"):
                self.assertIn(name, text)
            for misleading in ("往返", "五点", "去程", "回程"):
                self.assertNotIn(misleading, text)
        self.assertIn("折算 2 个玩具", report)
        self.assertIn("前方召回率 0.0%", report)
