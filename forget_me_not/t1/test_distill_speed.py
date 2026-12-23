"""Speed switches, graph output lifetime, outcomes and isolated GPU sizing."""
import json
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from . import distill, distill_scale as scale
from .distill_speed import StaticGraph, _clone, _copy


class SpeedTest(unittest.TestCase):
    def test_cli(self):
        base = ["--toy-root", ".", "--teacher", "f.pt", "--preset", "trot-precision"]
        normal = distill.options(base)
        fast = distill.options(base + ["--fast-distill"])
        self.assertEqual((normal.steps, normal.batch_envs, fast.steps, fast.batch_envs), (128, 8, 128, 64))
        self.assertTrue(fast.fused_tof and fast.teacher_graph and fast.lab_graph)
        self.assertEqual({k: v for k, v in vars(fast).items() if v != vars(normal)[k]},
                         dict(fast_distill=True, fused_tof=True, teacher_graph=True, batch_envs=64))
        cpu = distill.options(base + ["--fast-distill", "--device", "cpu", "--batch-envs", "16"])
        self.assertFalse(cpu.fused_tof or cpu.teacher_graph or cpu.lab_graph)
        self.assertEqual(cpu.batch_envs, 16)

    def test_graph_input_lifetime(self):
        inputs = (torch.randn(8, 3).T, (torch.zeros(3), torch.ones(4, dtype=torch.bool)))
        static = _clone(inputs)
        self.assertTrue(static[0].is_contiguous())
        inputs[0].zero_()
        self.assertGreater(float(static[0].abs().sum()), 0.)
        _copy(static, inputs)
        torch.testing.assert_close(static, inputs)
        with self.assertRaises(ValueError):
            _copy(static, (torch.zeros(1), inputs[1]))

    @unittest.skipUnless(torch.cuda.is_available(), "requires real CUDA graph capture")
    def test_changed_inputs_and_previous_label_storage(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            graph = StaticGraph()
            outputs = []
            def fn(inputs, shift):
                return dict(y=inputs[0] + shift, gate=inputs[0] >= shift)
            for i in range(7):
                args = (torch.full((16,), float(i), device="cuda"),), torch.tensor(4., device="cuda")
                outputs.append(graph.run(fn, *args))
            self.assertEqual(graph.replays, 4)
            for i, res in enumerate(outputs):
                self.assertTrue(bool((res["y"] == i + 4).all()))
                self.assertTrue(bool((res["gate"] == (i >= 4)).all()))

    def test_rollout_outcomes(self):
        from .distill_rollout import _terminal_totals, episode_totals
        rows, expected = [], []
        for i in range(3):
            reset = torch.tensor([True, True, False, True])
            demos = torch.tensor([False, i == 1, True, True])
            strong = torch.tensor([i == 0, True, False, False])
            info = dict(goal=torch.tensor([True, i == 1, False, True]),
                        episode_toy_events=torch.tensor([i, 0, 8, 0]),
                        episode_peak_toy_force_n=torch.tensor([60., 0., 95., 61.]),
                        timeout=torch.tensor([False, i != 1, False, False]),
                        outside=reset & False, numeric_reset=reset & False, fall=reset & False)
            rows.append((reset, demos, strong, info))
            expected.append(torch.stack((episode_totals(info, reset & ~demos), episode_totals(info, reset & demos))))
        result, counts = _terminal_totals(rows, reset)
        torch.testing.assert_close(result, torch.stack(expected).sum(0))
        self.assertEqual(counts.tolist(), [3, 1, 1, 2])
        self.assertEqual(_terminal_totals([], reset)[0].sum().item(), 0)


class ScaleTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.src = Path(directory.name)
        self.out = self.src / "new"
        self.argv = ["--from-run", str(self.src), "--toy-root", ".", "--out", str(self.out)]
        self.args = scale._arguments(self.argv)
        teacher = self.src / "frozen_teacher.pt"
        teacher.write_bytes(b"teacher snapshot")
        config = dict(num_envs=256, steps=128, seed=31517, layout_iters=25, teacher_only_iters=63,
                      anneal_iters=312, vision_dr="v25", task=distill.TASK, preset=distill.SYNC_PRESET,
                      teacher_sha256=distill.digest(teacher))
        self.ck = dict(config=config, iteration=500, optimizer=dict(step=500), course=dict(episodes=382, streak=1))
        torch.save(self.ck, self.src / "latest.pt")

    def test_new_run_preserves_optimizer_course_and_sample_count(self):
        old_hash = distill.digest(self.src / "latest.pt")
        def probe(args, ck, frozen, folder, lanes):
            return dict(lanes=lanes, used_mib=4096 + lanes * 8, free_mib=20480 - lanes * 8,
                        steps_per_second=lanes * 10)
        with patch.object(scale, "_check_budget"), patch.object(scale, "_probe", side_effect=probe):
            scale.main(self.argv + ["--tune-only"])
        self.assertEqual(distill.digest(self.src / "latest.pt"), old_hash)
        output = torch.load(self.out / "latest.pt", weights_only=True)
        self.assertEqual(output["config"]["num_envs"], 2048)
        self.assertEqual(output["course"], self.ck["course"])
        self.assertEqual(output["optimizer"], self.ck["optimizer"])
        self.assertEqual(output["steps_collected"], 500 * 256 * 128)
        self.assertEqual(output["scale_origin"]["num_envs"], 256)
        self.assertEqual((self.out / "frozen_teacher.pt").read_bytes(), b"teacher snapshot")
        self.assertFalse((self.out / "metrics.jsonl").exists())
        report = json.loads((self.out / "sizing.json").read_text())
        self.assertIn("--preset trot-precision-sync", report["resume"])
        self.assertIn("--num-envs 2048", report["resume"])
        self.assertFalse(self.args.no_teacher_graph)

    def test_oom_and_graph_failures_only_restart_probes(self):
        def fail(*args, stdout, **kwargs):
            print(next(errors), file=stdout)
            return subprocess.CompletedProcess(args, 1)
        errors = iter(("CUDA out of memory", "Teacher capture failed", "unknown exception"))
        with patch.object(subprocess, "run", side_effect=fail):
            def run(n):
                return scale._probe(self.args, self.ck, self.src / "frozen_teacher.pt", self.src / str(n), 512)
            self.assertEqual(run(0)["failed"], "oom")
            self.assertEqual(run(1)["failed"], "teacher_capture")
            self.assertTrue(self.args.no_teacher_graph)
            with self.assertRaisesRegex(RuntimeError, "unknown exception"):
                run(2)
        self.assertFalse(self.out.exists())

    def test_near_budget_favors_throughput(self):
        def result(n, i):
            if i == 0:
                return dict(lanes=n, failed="teacher_capture")
            if n > 2176:
                return dict(lanes=n, failed="oom")
            return dict(lanes=n, used_mib=5120 + n * 7, free_mib=18000 - n * 7,
                        steps_per_second=16000 if n == 2048 else 12000)
        best, trials = scale._tune(self.args, result)
        self.assertEqual(best["lanes"], 2048)
        self.assertTrue(any(r.get("failed") == "oom" for r in trials))
        with self.assertRaises(RuntimeError):
            scale._tune(self.args, lambda n, i: dict(lanes=n, failed="oom"))

    def test_no_overwrite_and_reject_wrong_teacher(self):
        (self.src / "frozen_teacher.pt").write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "teacher"):
            scale._snapshot(self.src, self.src / "other.pt")
        self.out.mkdir()
        with self.assertRaises(SystemExit):
            scale._arguments(self.argv)

    def test_skip_first_timing_but_keep_first_memory(self):
        r = dict(num_envs=256, student_updates=1, physics_replays_this_iter=640, teacher_graph=True,
                 teacher_graph_replays_this_iter=125, valid_samples=32768, rollout=128, student_only={"faults": 0},
                 teacher_only={"faults": 0}, sample_s=3., update_s=.6, sample_camera_s=.2, sample_teacher_s=.2,
                 sample_student_s=.2, sample_env_s=2., sample_other_s=.4, device_total_mib=24000,
                 torch_peak_mib=5200, device_sample_used_mib=7000, device_update_used_mib=8000,
                 steps_per_second=9000)
        rows = [dict(r, steps_per_second=100, device_sample_used_mib=8300), r, dict(r, steps_per_second=10000)]
        result = scale._summarize(rows, 256)
        self.assertEqual((result["used_mib"], result["steps_per_second"]), (8300, 9500))
        rows[-1]["valid_samples"] -= 1
        with self.assertRaises(RuntimeError):
            scale._summarize(rows, 256)
