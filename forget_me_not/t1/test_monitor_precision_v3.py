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
        for version in (1, 2, 3):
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

    @unittest.skipUnless(shutil.which("node"), "requires Node for dashboard JavaScript")
    def test_visible_metrics_and_report_use_segment_labels(self):
        run = dict(summarize({1: ROW}, CONFIG), name="walk", source="JSONL", status="fresh",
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
        card, report = json.loads(result.stdout)
        for text in (card, report):
            for name in ("全向精准落足 v3", "连续五维航点", "无碰撞段通过率", "前足首碰",
                         "UWB 数据年龄均值", "无碰推进加分", "落点风险召回率", "前方预测正格"):
                self.assertIn(name, text)
            for misleading in ("往返", "五点", "去程", "回程"):
                self.assertNotIn(misleading, text)
        self.assertIn("折算 2 个玩具", report)
        self.assertIn("前方召回率 0.0%", report)
