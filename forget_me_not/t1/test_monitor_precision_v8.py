"""V8 uses the V7 objective but adds an independent action-risk warm-up."""
import shutil
import unittest

from . import test_monitor_precision_v3 as cards
from . import test_monitor_precision_v7 as v7
from .monitor_stats import RISK_GATE, summarize


CONFIG = dict(v7.CONFIG, risk_warmup=True)
ROW = dict(v7.rollout(2, 1, 1, 3), risk_alpha=.25, risk_alpha_next=.251, risk_gate_streak=2,
           risk_gate_ready=1, risk_gate_windows=5, risk_gate_progress=.75, risk_gate_level=1, risk_gate_block=0, risk_gate_envs=128,
           first200_candidates=4, first200_invalid=1, first200_positives=2, first200_predicted=1,
           first200_tp=1, first200_mean_prob=.5, first200_brier=.25, first200_pooled_brier=.2,
           foothold_detected=1, foothold_risks=2, risk_memory_known=0,
           risk_memory_error_sum=0., collision_candidates=10)


class RiskWarmupMonitor(unittest.TestCase):
    def test_first_hit_cohort_independent_from_limbs_and_partial_tags(self):
        large = dict(ROW, first200_candidates=12, first200_positives=2, first200_predicted=3,
                     first200_tp=2, first200_mean_prob=.25, first200_brier=.125, first200_pooled_brier=.15)
        view = summarize({1: ROW, 2: large, 3: {"first200_candidates": 1000}}, CONFIG)
        self.assertNotIn("first200_candidates", view["cutoff"])
        for stats in view["windows"].values():
            for key, expected in dict(candidates=16, invalid=2, positives=4, predicted=4, tp=3,
                                      prevalence=.25, mean_prob=.3125, brier=.15625,
                                      pooled_brier=.1625, action_gain=.00625, brier_skill=1/6, precision=.75, recall=.75).items():
                self.assertAlmostEqual(stats["first200_"+key], expected)
        partial = dict(large)
        del partial["first200_pooled_brier"]
        for stats in summarize({1: ROW, 2: partial}, CONFIG)["windows"].values():
            self.assertNotIn("first200_action_gain", stats)
        zero = summarize({1: dict(ROW, first200_tp=0, first200_positives=0, first200_predicted=0)}, CONFIG)
        self.assertIsNone(zero["cutoff"]["first200_precision"])
        self.assertIsNone(zero["cutoff"]["first200_recall"])
        self.assertNotIn("first200_brier_skill", zero["cutoff"])

    def test_exact_gate_at_cutoff_even_if_tensorboard_still_flushing(self):
        old = dict(ROW, risk_alpha=0., risk_gate_level=0)
        for setup in (CONFIG, {"risk_warmup": True}, {}):
            view = summarize({1: old, 2: ROW}, setup)
            self.assertTrue(view["setup"]["precision_walk"])
            self.assertTrue(view["setup"]["risk_warmup"])
            for stats in [view["cutoff"], *view["windows"].values()]:
                for key in RISK_GATE:
                    self.assertEqual(stats[key], ROW[key])
                self.assertNotIn("risk_memory_known", stats)
                self.assertNotIn("risk_memory_coverage", stats)
                self.assertEqual(stats["foothold_risk_recall"], .5)
            partial = summarize({2: ROW, 3: {"risk_alpha_next": .35}}, setup)
            for stats in [partial["cutoff"], *partial["windows"].values()]:
                self.assertEqual(stats["risk_alpha_next"], .35)
                for key in set(RISK_GATE) - {"risk_alpha_next"}:
                    self.assertNotIn(key, stats)

    @unittest.skipUnless(shutil.which("node"), "requires Node for dashboard JavaScript")
    def test_gate_card_and_copied_text(self):
        render = cards.PrecisionMonitor().render
        for text in render(ROW, CONFIG):
            for label in ("全向精准落足 v8", "逐步接入", "本轮接入权重", "25.0%", "下轮接入权重", "25.1%",
                          "接入窗口等级", "接入窗口进度", "已完成接入窗口", "上个完整接入窗口",
                          "接入连续达标窗口", "历史 ToF 观测风险召回率", "轮迹风险召回率", "允许接入",
                          "按动作分组的 Brier 改善", "整机首碰有效预测数", "实测首碰窗口占比", "首碰 Brier 分数", "整机首碰查准率",
                          "整机首碰召回率", "首碰命中 / 预报数"):
                self.assertIn(label, text)
            self.assertNotIn("历史风险覆盖率", text)
            self.assertNotIn("回读候选点数", text)
            self.assertNotIn("v7 ·", text)
        for text in render(dict(risk_alpha=0., risk_gate_windows=0, risk_gate_ready=0), CONFIG):
            self.assertIn("预测暂不参与动作", text)
            self.assertIn("尚无完整窗口", text)
            self.assertNotIn("未达标", text)
        for text in render(dict(risk_alpha=1.), CONFIG):
            self.assertIn("已完全接入", text)
        for text in render({}, CONFIG):
            self.assertIn("接入状态未知", text)
            self.assertNotIn("未达标", text)
        for text in render(cards.ROW, v7.CONFIG):
            self.assertNotIn("接入状态", text)
            self.assertNotIn("风险预测慢启动", text)
            self.assertNotIn("整机首碰风险", text)

    @unittest.skipUnless(shutil.which("node"), "requires Node for dashboard JavaScript")
    def test_gate_reason_codes(self):
        render = cards.PrecisionMonitor().render
        for code, reason in enumerate(("预热未满", "样本不足", "运动表现未达标", "概率预测未达标",
                                       "数据无效", "等待第二个达标窗口"), 1):
            for text in render({"risk_gate_block": code}, CONFIG):
                self.assertIn(reason, text)
