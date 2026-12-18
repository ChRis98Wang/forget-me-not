"""Opt-in continuation of a t1-stable stepping-stone run."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import runner
from .curriculum import Curriculum
from .precision import MAX_LEVEL


def baseline():
    return dict(iteration=10000, total_samples=655360000, profile="paper",
                training=dict(num_envs=1024, steps=64, epochs=3, batch_envs=32,
                              minibatches=8, replay="packed", lr=3e-5),
                env=dict(terrain="stones", difficulty=1., stable=True, camera="tof_main", approach_m=.5),
                curriculum=dict(level=10, window=2048, generation=14, attempts=82, wins=75,
                                last_rate=.94580078125, stable=True, streak=1))


def config(ckpt, *options):
    args = runner.parser(True).parse_args(["--device", "cpu", *options])
    return runner.configure(args, ckpt, True)


class PrecisionRunnerTests(unittest.TestCase):
    def test_resume_preserves_partial_window_and_hysteresis(self):
        old = baseline()
        start, end, env, course = config(old, "--precision-stones")
        self.assertEqual((start, end, env["camera"], env["approach_m"]), (10000, 20000, "tof_main", .5))
        self.assertEqual(course.state(), dict(old["curriculum"], precision_stones=True))
        self.assertEqual((env["precision_level"], env["difficulty"]), (10, 1.))
        course.record(1966, 1800)
        course.apply(env)
        self.assertEqual((course.level, course.generation, env["precision_level"]), (11, 15, 11))
        self.assertEqual(course.last_rate, 1875 / 2048)
        for _ in range(4):
            course.record(2048, 0)
        course.apply(env)
        self.assertEqual((course.level, env["precision_level"], env["difficulty"]), (9, 10, .9))

        _, end, env, course = config(old)
        self.assertEqual((end, course.state()), (10000, baseline()["curriculum"]))
        course.record(1966, 1800)
        self.assertEqual(course.level, 10)
        self.assertNotIn("precision_level", env)

    def test_all_levels_and_cap(self):
        for level in range(MAX_LEVEL + 1):
            _, _, env, course = config({}, "--precision-stones", "--start-level", str(level))
            self.assertTrue(env["stable"] and course.stable)
            self.assertEqual(env["precision_level"], max(level, 10))
            self.assertEqual(env["terrain"], "stones" if level else "flat")
            if level >= 10:
                self.assertEqual(env["difficulty"], 1.)
        for _ in range(2):
            course.record(2048, 2048)
        self.assertEqual(course.level, MAX_LEVEL)

    def test_invalid_conversion(self):
        for ckpt, flags in [
            ({}, []),
            ({}, ["--start-level", str(MAX_LEVEL + 1)]),
            (dict(baseline(), curriculum=None), []),
            (dict(baseline(), curriculum=dict(level=10, stable=False)), []),
            (dict(baseline(), curriculum=dict(level=10, stable=True, challenge="toys")), []),
            (dict(baseline(), curriculum=dict(level=10, stable=True, challenge=None)), []),
            (baseline(), ["--start-level", "12"]),
            (baseline(), ["--terrain", "stones"]),
            (baseline(), ["--no-curriculum"]),
        ]:
            with self.subTest(ckpt=ckpt, flags=flags), self.assertRaises(ValueError):
                config(ckpt, "--precision-stones", *flags)
        with self.assertRaises(ValueError):
            Curriculum(level=11, stable=True)

    def test_real_optimizer_continuation_and_auto_resume(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            old, out = Path(tmp) / "baseline", Path(tmp) / "precision"
            command = ["server", "--device", "cpu", "--workers", "0", "--no-tensorboard", "--iterations", "1"]
            runner.main(command + ["--out", str(old), "--stable", "--start-level", "10",
                                   "--num-envs", "2", "--steps", "6", "--epochs", "1"])
            src = old / "latest.pt"
            initial = torch.load(src, weights_only=True)
            self.assertNotIn("precision_stones", initial["curriculum"])
            with self.assertRaises(SystemExit):
                runner.main(command + ["--out", str(old), "--precision-stones"])
            runner.main(command + ["--out", str(out), "--precision-stones", "--resume", str(src)])
            runner.main(command + ["--out", str(out)])
            latest = torch.load(out / "latest.pt", weights_only=True)
            self.assertEqual(torch.load(src, weights_only=True)["iteration"], 1)
            self.assertEqual((latest["iteration"], latest["total_samples"]), (3, 36))
            self.assertEqual(latest["optimizer"]["state"][0]["step"].item(), 3)
            self.assertEqual(latest["training"], initial["training"])
            self.assertEqual(latest["curriculum"], dict(initial["curriculum"], precision_stones=True))
            self.assertEqual(latest["env"], dict(initial["env"], precision_level=10))
