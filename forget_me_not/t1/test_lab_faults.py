"""T1 solver-fault regressions runnable without Newton or CUDA."""
from contextlib import redirect_stderr, redirect_stdout
from enum import IntFlag
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import runner, train
from .lab_faults import OverflowPolicy, epa_workspace
from .monitor_stats import summarize


class Flags(IntFlag):
    NEFC = 1
    NARROWPHASE = 8
    EPA_HORIZON = 256
    ITERATIONS = 512
    LS_ITERATIONS = 1024
    BADQACC = 4096


class LabFaults(unittest.TestCase):
    def test_workspace_scoped_even_after_exception(self):
        convex = SimpleNamespace(MJ_MAX_EPAHORIZON=24)
        with self.assertRaisesRegex(RuntimeError, "test"):
            with epa_workspace(convex):
                self.assertEqual(convex.MJ_MAX_EPAHORIZON, 64)
                raise RuntimeError("test")
        self.assertEqual(convex.MJ_MAX_EPAHORIZON, 24)
        convex.MJ_MAX_EPAHORIZON = 96
        with epa_workspace(convex):
            self.assertEqual(convex.MJ_MAX_EPAHORIZON, 96)

    def test_transient_and_mixed_flags_at_training_scale(self):
        policy = OverflowPolicy(Flags)
        history = torch.zeros((10, 1024), dtype=torch.int32)
        history[0] = int(Flags.ITERATIONS | Flags.LS_ITERATIONS)
        history[3, 17] = int(Flags.EPA_HORIZON)
        history[4, 17] = int(Flags.EPA_HORIZON)
        history[6, 23] = int(Flags.BADQACC)
        epa, fatal = policy.masks(history)
        bad = (history & policy.local).ne(0).any(0)
        self.assertEqual(bad.nonzero().flatten().tolist(), [17, 23])
        self.assertEqual(epa.nonzero().flatten().tolist(), [17])
        self.assertFalse(fatal.any())
        with TemporaryDirectory() as folder, redirect_stderr(StringIO()):
            path = Path(folder) / "faults.jsonl"
            policy.report(history, bad.numpy(), fatal.numpy(), 10, 9, path)
            event = json.loads(path.read_text())
            self.assertFalse(event["fatal"])
            self.assertEqual(event["details"][0], dict(env=17, flags="EPA_HORIZON", bits=256, first_substep=3))
            for flag in (Flags.NEFC, Flags.NARROWPHASE, 1 << 20):
                history[5, 17] = int(flag | Flags.EPA_HORIZON)
                _, fatal = policy.masks(history)
                self.assertEqual(fatal.nonzero().flatten().tolist(), [17])
                with self.assertRaisesRegex(RuntimeError, f"bits={int(flag)},"):
                    policy.report(history, bad.numpy(), fatal.numpy(), 10, 9, path)
                self.assertTrue(json.loads(path.read_text().splitlines()[-1])["fatal"])

    def test_monitor_keeps_epa_as_a_subset(self):
        rows = {1: dict(episodes=3, successes=1, numeric_reset=2, epa_reset=1),
                2: dict(episodes=1, successes=0, numeric_reset=1, epa_reset=1)}
        stats = summarize(rows, {})["windows"]["20"]
        self.assertEqual((stats["episodes"], stats["numeric_reset"], stats["epa_reset"]), (4, 3, 2))

    def test_failed_tenth_collection_keeps_ninth_update_and_can_resume(self):
        # Exercise real recurrent PPO and checkpointing with a small CPU stream.
        start = train.Stream.start
        def cpu_stream(model, count, env, seed, workers, course, engine, **options):
            return start(model, count, env, seed, 0, course, "mujoco")

        def collect(model, stream, *args, **kwargs):
            if stream.envs.iteration == 2:
                self.assertEqual(torch.load(latest, weights_only=True)["iteration"], 1)
            if stream.envs.iteration == 10:
                stream.tracker.course.level = 5
                stream.tracker.course.apply(stream.tracker.config)
                raise RuntimeError("Newton MJWarp buffer overflow")
            return train.collect(model, stream, *args, **kwargs)

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as folder, redirect_stderr(StringIO()), redirect_stdout(StringIO()), \
                patch.object(runner.Stream, "start", side_effect=cpu_stream):
            latest = Path(folder) / "latest.pt"
            args = ["server", "--engine", "isaaclab", "--device", "cpu", "--challenge", "bridge",
                    "--waypoint", "--out", folder, "--no-tensorboard", "--num-envs", "2",
                    "--steps", "5", "--epochs", "1", "--until", "10"]
            with patch.object(runner, "collect", side_effect=collect), self.assertRaisesRegex(RuntimeError, "overflow"):
                runner.main(args + ["--fresh"])
            data = torch.load(latest, weights_only=True)
            self.assertEqual((data["iteration"], data["total_samples"], data["env"]["vision_steps"]), (9, 90, 45))
            self.assertEqual((data["curriculum"]["level"], data["env"]["difficulty"]), (0, 0.))
            self.assertEqual(data["optimizer"]["state"][0]["step"].item(), 9)
            runner.main(args)
            self.assertEqual(torch.load(latest, weights_only=True)["iteration"], 10)
            rows = (Path(folder) / "metrics.jsonl").read_text().splitlines()
            self.assertEqual([json.loads(s)["iteration"] for s in rows], list(range(1, 11)))
