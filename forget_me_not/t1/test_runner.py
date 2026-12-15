"""Regression tests for server launches, recurrent microbatches and restart semantics."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import runner, train
from .curriculum import Curriculum, EpisodeTracker
from .policy import T1Policy


class RunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_camera_and_legacy_configuration(self):
        def config(*options, resume=None):
            args = runner.parser(True).parse_args(["--device", "cpu", *options])
            return runner.configure(args, resume or {}, True)

        _, end, env, course = config()
        self.assertEqual((end, env["camera"], env["approach_m"], course.level), (10000, "tof_main", .5, 0))
        self.assertEqual((env["frequency"], env["duty"]), (1.65, .6))
        old = dict(iteration=60, env=dict(terrain="stones", difficulty=.15, approach_m=.30))
        _, _, env, course = config(resume=old)
        self.assertEqual((env["camera"], env["pitch_deg"], env["difficulty"], course), ("legacy", 25., .15, None))
        _, _, env, _ = config("--camera", "tof_main", "--pitch-deg", "9.", resume=old)
        self.assertEqual((env["approach_m"], env["pitch_deg"]), (.50, 9.))
        with self.assertRaises(ValueError):
            config("--curriculum", "--terrain", "flat")
        with self.assertRaises(ValueError):
            config("--batch-envs", "0")

    def test_curriculum_ignores_old_episodes(self):
        cfg = {}
        course = Curriculum(window=2)
        tracker = EpisodeTracker(3, cfg, course)

        def finish(mask, success=True):
            info = dict(stage="back", progress=.8, success=success)
            tracker.step(np.ones(3), np.array(mask, dtype=bool), [info]*3)

        finish([1, 1, 0])
        self.assertEqual((course.level, cfg["terrain"], course.last_rate), (1, "stones", 1.))
        finish([1, 0, 1], False)  # The last row still came from the original flat course.
        self.assertEqual((course.level, course.attempts), (1, 1))
        finish([0, 1, 0], False)
        self.assertEqual((course.level, cfg["terrain"], course.generation), (0, "flat", 2))
        self.assertAlmostEqual(tracker.metrics()["success_rate"], 2/5)
        self.assertNotIn("success_rate", tracker.metrics())
        last = Curriculum(level=10, window=10)
        last.record(10, 8)
        self.assertEqual(last.level, 10)
        last.record(10, 2)
        self.assertEqual(last.level, 10)

    def test_split_gradients_equal_full_with_asymmetric_resets(self):
        torch.manual_seed(97)
        model = T1Policy()
        stream = train.Stream.start(model, 3, dict(terrain="stones", camera="tof_main"), 42)
        self.addCleanup(stream.envs.close)
        stream.envs[0].max_steps = 4
        initial, batch = train.collect(model, stream, 11)
        # lr=0 lets us compare clipped gradients of the very same rollout twice.
        opt = train.make_optimizer(model, 0.)
        full = train.update(model, opt, initial, batch, 1)
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        part = train.update(model, opt, initial, batch, 1, batch_envs=2)
        self.assertEqual(full["timeouts"], 2.)
        self.assertAlmostEqual(full["loss"], part["loss"], places=4)
        for name, param in model.named_parameters():
            if name in grads:
                torch.testing.assert_close(param.grad, grads[name], rtol=1.e-4, atol=1.e-5, msg=name)

    def test_interrupted_metrics_and_partial_line(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "metrics.jsonl"
            kept = b'{"iteration": 10}\n'
            tail = b'{"iteration": 11}\n{"iteration": 1'
            path.write_bytes(kept + tail)
            runner.recover_log(path, 10)
            self.assertEqual(path.read_bytes(), kept)
            self.assertEqual(next(Path(root).glob("interrupted_*.jsonl")).read_bytes(), tail)

    def test_repeated_launch_preserves_progress(self):
        args = runner.parser(True).parse_args(["--device", "cpu", "--start-level", "0"])
        saved = Curriculum(level=4, generation=4, attempts=18, wins=14)
        _, _, env, course = runner.configure(args, dict(curriculum=saved.state()), True)
        self.assertEqual(course, saved)
        self.assertEqual(env["difficulty"], .30)

    def test_automatic_resume_and_lock(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            out = Path(root)
            command = ["server", "--device", "cpu", "--out", root, "--workers", "0",
                       "--no-tensorboard", "--steps", "6", "--epochs", "1", "--num-envs", "2"]
            runner.main(command + ["--iterations", "1", "--start-level", "2", "--lr", ".00003", "--window", "5"])
            latest = out / "latest.pt"
            before = torch.load(latest, weights_only=True)
            runner.main(command + ["--until", "2", "--archive-every", "2"])
            after = torch.load(latest, weights_only=True)
            self.assertEqual(after["iteration"], 2)
            self.assertEqual(after["total_samples"], 24)
            self.assertEqual(after["env"], before["env"])
            self.assertEqual(after["curriculum"], before["curriculum"])
            self.assertEqual(after["training"]["lr"], .00003)
            self.assertEqual(after["optimizer"]["state"][0]["step"].item(), 2)
            self.assertTrue((out / "update_0000002.pt").exists())
            runner.main(command + ["--until", "2"])
            rows = [json.loads(line) for line in (out / "metrics.jsonl").read_text().splitlines()]
            self.assertEqual([r["iteration"] for r in rows], [1, 2])
            with runner.locked_run(out):
                with self.assertRaises(ValueError):
                    with runner.locked_run(out):
                        self.fail("A second trainer acquired the lock")
