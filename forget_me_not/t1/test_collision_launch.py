"""From-scratch V6, matching resume only, and collision head deployment."""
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

from . import gait, precision_export, precision_terrain, runner
from .inference import T1Controller
from .test_foothold_launch import configure
from .test_precision_integration import _solver


V6 = "--precision-walk-v6"
SCHEMA = dict(collision_probability=True, collision_loss_weight=.2, collision_threshold_m=0.,
              margin_threshold_m=.01, risk_version=1, contact_horizon_ticks=10,
              contact_threshold_n=.5, contact_loss_weight=.1)


class CollisionLaunch(unittest.TestCase):
    def test_distinct_output_and_guards(self):
        with patch.object(runner, "locked_run"), patch.object(runner, "run") as run:
            runner.main(["server", V6, "--fresh"])
        self.assertEqual(run.call_args.args[0].out, Path("runs/t1_lab31_precision-walk-v6"))
        v5 = dict(training=dict(precision_walk=True, fmn_toys=True, spatial_toys=True, foothold_memory=True,
                                toy_objective=precision_terrain.V4_OBJECTIVE))
        v6 = dict(training=dict(v5["training"], **SCHEMA))
        for old in ("--precision-walk", *(f"--precision-walk-v{i}" for i in range(2, 6))):
            with self.assertRaisesRegex(ValueError, "single"):
                configure(V6, old)
            with self.assertRaisesRegex(ValueError, "V6"):
                configure(old, "--resume", "v6.pt", saved=v6)
            with self.assertRaisesRegex(ValueError, "init-from"):
                configure(old, "--init-from", "v6.pt", saved=v6)
        with self.assertRaisesRegex(ValueError, "V6"):
            configure(V6, "--resume", "v5.pt", saved=v5)
        for saved in (v5, v6):
            with self.assertRaisesRegex(ValueError, "init-from"):
                configure(V6, "--init-from", "old.pt", saved=saved)
        with self.assertRaisesRegex(ValueError, "training checkpoint"):
            configure(V6, "--resume", "actor.pt", saved=dict(v6, deployment="t1_precision_collision_v1"))
        for wrong in (dict(foothold_memory=False), dict(risk_version=2), dict(collision_threshold_m=.01),
                      dict(margin_threshold_m=0.), dict(collision_loss_weight=.9), dict(contact_threshold_n=5.),
                      dict(contact_horizon_ticks=1), dict(contact_loss_weight=.9)):
            with self.assertRaisesRegex(ValueError, "Invalid V6"):
                configure(V6, "--resume", "broken.pt", saved=dict(training=dict(v6["training"], **wrong)))
        with self.assertRaisesRegex(ValueError, "contact forecast window"):
            configure(V6, "--fresh", "--steps", "9")
        self.assertEqual(configure(V6, "--fresh", "--steps", "10")[0].steps, 10)
        with patch.object(runner, "resolve_device", return_value="cuda:0"):
            with self.assertRaisesRegex(ValueError, "budget"):
                configure(V6, "--device", "cuda", "--cuda-budget-gib", "21")

    @unittest.skipUnless(find_spec("warp"), "requires Warp CPU")
    def test_fresh_resume_and_strict_export(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp, _solver(), redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            out = Path(tmp)
            flags = ["server", V6, "--device", "cpu", "--num-envs", "2", "--steps", "16", "--profile", "small",
                     "--epochs", "1", "--minibatches", "1", "--iterations", "1", "--threads", "1",
                     "--no-tensorboard", "--out", str(out)]
            with patch.object(torch, "load", side_effect=AssertionError("unexpected transfer")):
                runner.main([*flags, "--fresh"])
            path = out / "latest.pt"
            with self.assertRaises(SystemExit):
                runner.main([*flags, "--fresh"])
            runner.main(flags)
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual((ckpt["iteration"], ckpt["total_samples"], ckpt["curriculum"]["level"]), (2, 64, 0))
            self.assertTrue(configure("--resume", str(path), saved=ckpt)[0].collision_probability)
            self.assertTrue(any(float(s["step"]) == 2 for s in ckpt["optimizer"]["state"].values()))
            self.assertEqual(ckpt["training"]["toy_objective"], precision_terrain.V4_OBJECTIVE)
            for row in map(json.loads, (out / "metrics.jsonl").read_text().splitlines()):
                self.assertTrue(0. <= row["collision_brier"] <= 1.)
                self.assertTrue(0. <= row["margin_brier"] <= 1.)
                self.assertEqual(row["collision_candidates"], 196*row["camera_frames"])
                self.assertEqual(row["collision_invalid"], 0)
                self.assertEqual(row["contact200_candidates"], 2*4*2)  # two fresh complete windows per lane
                self.assertEqual(row["contact200_invalid"], 0)
                self.assertTrue(0. <= row["contact200_brier"] <= 1.)
                self.assertLess(row["first_minibatch_kl"], 1.e-4)
                self.assertEqual((row["numeric_reset"], row["ppo_steps"]), (0, 1))
            actor = out / "actor.pt"
            precision_export.export(path, actor)
            payload = torch.load(actor, map_location="cpu", weights_only=True)
            self.assertEqual(payload["deployment"], "t1_precision_collision_v1")
            for training in (ckpt["training"], payload["training"], json.loads((out / "config_0.json").read_text())):
                self.assertTrue(training["foothold_memory"] and training["spatial_toys"])
                self.assertEqual({k: training[k] for k in SCHEMA}, SCHEMA)
            deployed = T1Controller.from_checkpoint(actor)
            self.assertTrue(deployed.policy.collision_probability)
            self.assertFalse(any(k.startswith(("critic.", "toy_")) for k in payload["model"]))
            original = T1Controller.from_checkpoint(path)
            # Compare the command and the entire held memory across both
            # camera and control-only ticks using raw V25 input and timestamps.
            for i in range(7):
                frame = dict(depth_m=np.ones((190, 288), np.float32),
                             depth_time_s=i*gait.DT-.06) if i % 5 == 0 else {}
                inputs = dict(time_s=i*gait.DT, command=[.5, .1, 0., 1., 3.], q=gait.HOME,
                              qd=np.zeros(12), omega=[0., 0., .1], gravity=[0., 0., -1.], **frame)
                np.testing.assert_array_equal(original.step(**inputs), deployed.step(**inputs))
                torch.testing.assert_close(original.memory, deployed.memory, rtol=0., atol=0.)
            for prefix in ("risk_head.", "risk_embedding."):
                keys = [k for k in ckpt["model"] if k.startswith(prefix)]
                self.assertTrue(keys)
                for k in keys:
                    torch.testing.assert_close(payload["model"][k], ckpt["model"][k], rtol=0., atol=0.)
                key = keys[0]
                tensor = payload["model"].pop(key)
                torch.save(payload, actor)
                with self.assertRaises((ValueError, RuntimeError)):
                    T1Controller.from_checkpoint(actor)
                payload["model"][key] = tensor
            payload["training"]["margin_threshold_m"] = .02
            torch.save(payload, actor)
            with self.assertRaisesRegex(ValueError, "schema"):
                T1Controller.from_checkpoint(actor)
