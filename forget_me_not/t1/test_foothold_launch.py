"""V5 keeps V4 scoring and needs a distinct actor and output directory."""
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import foothold_memory, precision_eval, precision_export, precision_terrain, runner
from .inference import T1Controller
from .test_precision_integration import _solver


V4 = "--precision-walk-v4"
V5 = "--precision-walk-v5"


def configure(*flags, saved=None):
    args = runner.parser(True).parse_args(["--device", "cpu", *flags])
    _, _, env, course = runner.configure(args, saved or {}, True)
    return args, env, course


class FootholdLaunch(unittest.TestCase):
    def test_version_and_resume_guards(self):
        v4 = dict(training=dict(precision_walk=True, fmn_toys=True, spatial_toys=True,
                                toy_objective=precision_terrain.V4_OBJECTIVE))
        v5 = dict(training=dict(v4["training"], foothold_memory=True))
        with self.assertRaisesRegex(ValueError, "init-from"):
            configure(V5, "--resume", "v4.pt", saved=v4)
        for old in ("--precision-walk", "--precision-walk-v2", "--precision-walk-v3", V4):
            with self.assertRaisesRegex(ValueError, "single"):
                configure(V5, old)
            with self.assertRaisesRegex(ValueError, "init-from"):
                configure(old, "--resume", "v5.pt", saved=v5)
            with self.assertRaisesRegex(ValueError, "precision-walk-v5"):
                configure(old, "--init-from", "v5.pt", saved=v5)
        with self.assertRaisesRegex(ValueError, "training checkpoint"):
            configure(V5, "--init-from", "actor.pt", saved=dict(v4, deployment="t1_precision_spatial_v1"))
        with self.assertRaisesRegex(ValueError, "Invalid V5"):
            configure(V5, "--resume", "broken.pt", saved=dict(training=dict(foothold_memory=True)))
        with patch.object(runner, "resolve_device", return_value="cuda:0"):
            with self.assertRaisesRegex(ValueError, "budget"):
                configure(V5, "--device", "cuda", "--cuda-budget-gib", "21")

    def test_v5_can_start_at_matching_level_and_resume_unversioned(self):
        old_args, env, course = configure(V4, "--fresh", "--start-level", "1")
        saved = dict(profile=old_args.profile, iteration=20, curriculum=course.state(), env=env,
                     training=dict(precision_walk=True, fmn_toys=True, spatial_toys=True,
                                   engine="isaaclab", toy_objective=precision_terrain.V4_OBJECTIVE))
        args, target, new = configure(V5, "--init-from", "v4.pt", "--start-level", "1", saved=saved)
        self.assertTrue(args.foothold_memory and args.spatial_toys)
        self.assertEqual((target, new.state()), (env, course.state()))
        saved["training"]["foothold_memory"] = True
        args, target, new = configure("--resume", "v5.pt", saved=saved)
        self.assertTrue(args.foothold_memory and args.spatial_toys)
        self.assertEqual((target, new.state()), (env, course.state()))

    def test_default_destination(self):
        with patch.object(runner, "locked_run"), patch.object(runner, "run") as run:
            runner.main(["server", V5, "--fresh"])
        args = run.call_args.args[0]
        self.assertEqual(args.out, Path("runs/t1_lab31_precision-walk-v5"))

    @unittest.skipUnless(find_spec("warp"), "requires Warp CPU")
    def test_migrate_resume_and_strict_export(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp, _solver(), redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            old, new = Path(tmp) / "old", Path(tmp) / "new"
            common = ["server", "--device", "cpu", "--num-envs", "2", "--steps", "10", "--profile", "small",
                      "--epochs", "1", "--minibatches", "1", "--iterations", "1", "--threads", "1",
                      "--no-tensorboard"]
            runner.main([*common, V4, "--fresh", "--out", str(old)])
            previous = torch.load(old / "latest.pt", map_location="cpu", weights_only=True)
            self.assertNotIn("foothold_memory", previous["training"])
            flags = [*common, V5, "--out", str(new)]
            optimizer = runner.make_optimizer

            def verify_before_ppo(model, *args, **kwargs):
                self.assertTrue(model.foothold_memory)
                weights = model.state_dict()
                for key, original in previous["model"].items():
                    if key in ("actor.memory_encoder.0.weight", "actor.residual_encoder.0.weight"):
                        split = original.shape[1] - model.relief_dim
                        before, added, relief = weights[key].split((split, model.foothold_dim, model.relief_dim), 1)
                        self.assertFalse(added.any())
                        torch.testing.assert_close(torch.cat((before, relief), 1), original, rtol=0., atol=0.)
                    else:
                        torch.testing.assert_close(weights[key], original, rtol=0., atol=0., msg=key)
                return optimizer(model, *args, **kwargs)

            with patch.object(runner, "make_optimizer", side_effect=verify_before_ppo) as create, \
                    patch.object(foothold_memory, "exposure_pose", wraps=foothold_memory.exposure_pose) as align:
                runner.main([*flags, "--init-from", str(old / "latest.pt"), "--start-level", "1"])
                create.assert_called_once()
                self.assertGreaterEqual(align.call_count, 2)
                age = align.call_args.args[1]
                self.assertTrue(((age >= 2) & (age <= 6)).all())
            runner.main(flags)
            path = new / "latest.pt"
            ckpt = torch.load(path, map_location="cpu", weights_only=True)
            self.assertTrue(ckpt["training"]["foothold_memory"] and ckpt["training"]["spatial_toys"])
            self.assertEqual(ckpt["training"]["toy_objective"], precision_terrain.V4_OBJECTIVE)
            self.assertEqual((ckpt["iteration"], ckpt["curriculum"]["level"]), (2, 1))
            self.assertEqual(len(ckpt["optimizer"]["param_groups"]), 4)
            self.assertTrue(configure("--resume", str(path), saved=ckpt)[0].foothold_memory)
            for row in map(json.loads, (new / "metrics.jsonl").read_text().splitlines()):
                self.assertTrue(0. <= row["foothold_known_rate"] <= 1.)
                self.assertLess(row["first_minibatch_kl"], 1.e-4)
                self.assertEqual((row["numeric_reset"], row["ppo_steps"]), (0, 1))
            actor = new / "actor.pt"
            precision_export.export(path, actor)
            payload = torch.load(actor, map_location="cpu", weights_only=True)
            self.assertEqual(payload["deployment"], "t1_precision_foothold_v1")
            self.assertTrue(payload["training"]["foothold_memory"])
            deployed = T1Controller.from_checkpoint(actor)
            self.assertTrue(deployed.policy.foothold_memory)
            log = StringIO()
            with redirect_stdout(log), patch.object(foothold_memory, "exposure_pose",
                                                   wraps=foothold_memory.exposure_pose) as align:
                precision_eval.main([str(actor), "--directions", "0", "--seeds", "1",
                                     "--distance", ".2", "--foothold-mode", "attention"])
                self.assertTrue(align.called)
                self.assertIn(align.call_args.args[1].item(), range(2, 7))
            config, trial, sector = map(json.loads, log.getvalue().splitlines())
            self.assertEqual(config["foothold_mode"], "attention")
            self.assertEqual((trial["frames_after_fill"], sector["trials_after_fill"]), (0, 0))
            with self.assertRaises(SystemExit):
                precision_eval.main([str(old / "latest.pt"), "--foothold-mode", "off"])
            self.assertFalse(any(k.startswith(("critic.", "toy_")) for k in payload["model"]))
