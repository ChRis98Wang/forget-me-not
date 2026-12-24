"""Keep V7 training and deployment tied to their own motion-conditioned grids."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import gait, precision_export, runner
from .collision_risk import COLLISION_METADATA
from .inference import T1Controller
from .test_foothold_launch import configure
from .test_precision_integration import _solver


V7 = "--precision-walk-v7"


class DynamicLaunch(unittest.TestCase):
    def test_version_and_transfer_guards(self):
        with patch.object(runner, "locked_run"), patch.object(runner, "run") as run:
            runner.main(["server", V7, "--fresh"])
        self.assertEqual(run.call_args.args[0].out, Path("runs/t1_lab31_precision-walk-v7"))
        old = dict(training=dict(foothold_memory=True, **COLLISION_METADATA))
        new = dict(training=dict(old["training"], dynamic_footholds=True),
                   env=dict(walk_reward_v7=True))
        for flag in ("--precision-walk", *(f"--precision-walk-v{i}" for i in range(2, 7))):
            with self.assertRaisesRegex(ValueError, "single"):
                configure(V7, flag)
            with self.assertRaisesRegex(ValueError, "V7"):
                configure(flag, "--resume", "v7.pt", saved=new)
            with self.assertRaisesRegex(ValueError, "init-from"):
                configure(flag, "--init-from", "v7.pt", saved=new)
        with self.assertRaisesRegex(ValueError, "V7"):
            configure(V7, "--resume", "v6.pt", saved=old)
        with self.assertRaisesRegex(ValueError, "init-from"):
            configure(V7, "--init-from", "old.pt", saved=old)
        with patch.object(runner, "resolve_device", return_value="cuda:0"):
            with self.assertRaisesRegex(ValueError, "budget"):
                configure(V7, "--fresh", "--cuda-budget-gib", "21")
        with TemporaryDirectory() as tmp:
            args = runner.parser(True).parse_args([V7, "--out", tmp])
            with self.assertRaisesRegex(ValueError, "fresh"):
                runner.run(args, server=True)

    @unittest.skipUnless(find_spec("warp"), "requires Warp CPU")
    def test_training_resume_and_dynamic_actor_export(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp, _solver(), redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            out = Path(tmp)
            flags = ["server", V7, "--device", "cpu", "--num-envs", "2", "--steps", "16", "--profile", "small",
                     "--epochs", "1", "--minibatches", "1", "--iterations", "1", "--threads", "1",
                     "--no-tensorboard", "--out", str(out)]
            runner.main([*flags, "--fresh"])
            runner.main(flags)
            path = out / "latest.pt"
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual((ckpt["iteration"], ckpt["total_samples"], ckpt["curriculum"]["level"]), (2, 64, 0))
            self.assertTrue(configure("--resume", str(path), saved=ckpt)[0].dynamic_footholds)
            for row in map(json.loads, (out / "metrics.jsonl").read_text().splitlines()):
                self.assertEqual((row["numeric_reset"], row["ppo_steps"], row["collision_invalid"]), (0, 1, 0))
                self.assertLess(row["first_minibatch_kl"], 1.e-4)
                self.assertGreater(row["wheel_sweep_queries"], 0)
                self.assertTrue(0. <= row["wheel_sweep_brier"] <= 1.)
                self.assertGreaterEqual(row["wheel_sweep_loss"], 0.)
                self.assertEqual(row["return_steps"], 0)
            actor = out / "actor.pt"
            precision_export.export(path, actor)
            payload = torch.load(actor, map_location="cpu", weights_only=True)
            self.assertEqual(payload["deployment"], "t1_precision_dynamic_v1")
            self.assertFalse(any(k.startswith(("critic.", "toy_")) for k in payload["model"]))
            for state in (ckpt, payload):
                self.assertTrue(state["training"]["dynamic_footholds"] and state["env"]["walk_reward_v7"])
                self.assertEqual(state["training"]["toy_objective"], "omni_footprint_v7")
            original = T1Controller.from_checkpoint(path)
            deployed = T1Controller.from_checkpoint(actor)
            for i in range(12):
                frame = dict(depth_m=np.ones((190, 288), np.float32),
                             depth_time_s=i*gait.DT-.06) if i % 5 == 0 else {}
                inputs = dict(time_s=i*gait.DT, command=[-.5, .1, 0., 1., 3.], q=gait.HOME,
                              qd=np.zeros(12), omega=[0., 0., .1], gravity=[0., 0., -1.], **frame)
                np.testing.assert_array_equal(original.step(**inputs), deployed.step(**inputs))
                torch.testing.assert_close(original.memory, deployed.memory, rtol=0., atol=0.)
            for wrong in (dict(training=dict(ckpt["training"], dynamic_footholds=False)),
                          dict(training=dict(ckpt["training"], toy_objective="omni_footprint_v4")),
                          dict(env=dict(ckpt["env"], walk_reward_v7=False))):
                with self.assertRaisesRegex(ValueError, "V7"):
                    configure(V7, "--resume", str(path), saved=dict(ckpt, **wrong))
            payload["env"]["walk_reward_v7"] = False
            torch.save(payload, actor)
            with self.assertRaises(ValueError):
                T1Controller.from_checkpoint(actor)
