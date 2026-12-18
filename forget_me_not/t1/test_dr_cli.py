"""T1 randomization presets, checkpoint boundaries and seeded MuJoCo playback."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import domain, evaluate, runner, vision_dr
from .env import T1Env
from .inference import T1Controller
from .vector import VectorEnv


class RandomizationCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_training_defaults_and_legacy_checkpoints(self):
        def presets(*options, ckpt=None):
            args = runner.parser(False).parse_args(options)
            _, _, env, _ = runner.configure(args, ckpt or {}, False)
            return env["dr_preset"], env["vision_dr"]

        self.assertEqual(presets(), ("off", "off"))
        for name in ("deploy", "wbc"):
            self.assertEqual(presets("--dr-preset", name), (name, "deploy"))
            self.assertEqual(presets("--dr-preset", name, "--vision-dr", "off"), (name, "off"))
        self.assertEqual(presets("--vision-dr", "strong"), ("off", "strong"))
        legacy = dict(profile="small", iteration=11, env=dict(terrain="flat"))
        self.assertEqual(presets(ckpt=legacy), ("off", "off"))
        for option in ("--dr-preset", "--vision-dr"):
            with self.assertRaisesRegex(ValueError, "--init-from"):
                presets(option, "deploy", ckpt=legacy)
        self.assertEqual(presets("--init-from", "old.pt", "--dr-preset", "wbc", ckpt=legacy),
                         ("wbc", "deploy"))

    def test_cpu_training_resume_and_transfer(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            src, dst = Path(root)/"original", Path(root)/"transfer"
            base = ["server", "--device", "cpu", "--workers", "0", "--no-tensorboard",
                    "--iterations", "1", "--steps", "6", "--epochs", "1", "--num-envs", "2"]
            command = base + ["--out", str(src)]
            runner.main(command + ["--dr-preset", "wbc", "--vision-dr", "strong"])
            runner.main(command + ["--dr-preset", "wbc"])
            path = src/"latest.pt"
            saved = torch.load(path, map_location="cpu", weights_only=True)
            self.assertEqual(saved["iteration"], 2)
            config = json.loads((src/"config_1.json").read_text())
            for record in (saved, config):
                self.assertEqual(record["env"]["dr_preset"], "wbc")
                self.assertEqual(record["env"]["vision_dr"], "strong")
                for key, params in (("domain_randomization", domain.describe("wbc")),
                                    ("vision_randomization", vision_dr.describe("strong"))):
                    self.assertEqual(json.loads(json.dumps(record[key])), json.loads(json.dumps(params)))
            with self.assertRaises(SystemExit):
                runner.main(command + ["--dr-preset", "deploy"])
            with self.assertRaises(SystemExit):
                runner.main(command + ["--resume", str(path), "--vision-dr", "off"])
            self.assertEqual(T1Controller.from_checkpoint(path).frequency, saved["env"]["frequency"])
            runner.main(base + ["--out", str(dst), "--init-from", str(path), "--dr-preset", "deploy"])
            new = torch.load(dst/"latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual((new["iteration"], new["total_samples"]), (1, 12))
            self.assertEqual((new["env"]["dr_preset"], new["env"]["vision_dr"]), ("deploy", "deploy"))

    def test_viewer_inherits_and_overrides_each_preset_independently(self):
        original = evaluate.episode

        def short_episode(env, *args, **kwargs):
            env.max_steps = 1
            return original(env, *args, **kwargs)

        def report(*args):
            with patch.object(evaluate, "episode", short_episode), redirect_stdout(StringIO()) as output:
                evaluate.main([*args, "--episodes", "1"])
            result = json.loads(output.getvalue())
            self.assertEqual(result["domain_randomization"]["preset"], result["env"]["dr_preset"])
            self.assertEqual(result["vision_randomization"]["preset"], result["env"]["vision_dr"])
            row = result["episodes"][0]
            self.assertEqual("dr_sample" in row, result["env"]["dr_preset"] != "off")
            self.assertEqual("vision_sample" in row, result["env"]["vision_dr"] != "off")
            if "dr_sample" in row:
                self.assertIn(row["dr_sample"]["delay"], domain.DELAY_TICKS)
            if "vision_sample" in row:
                self.assertEqual(len(row["vision_sample"]["mount"]), 3)
            return result["env"]["dr_preset"], result["env"]["vision_dr"]

        self.assertEqual(report("--reference"), ("off", "off"))
        self.assertEqual(report("--reference", "--dr-preset", "deploy"), ("deploy", "off"))
        with TemporaryDirectory() as root, patch.object(evaluate, "_viewer", return_value=nullcontext()) as viewer:
            path = Path(root)/"actor.pt"
            checkpoint = dict(profile="small", model=runner.T1Policy().state_dict(), env={})
            torch.save(checkpoint, path)
            args = ["--checkpoint", str(path)]
            self.assertEqual(report(*args), ("off", "off"))
            checkpoint["env"].update(dr_preset="wbc", vision_dr="strong")
            torch.save(checkpoint, path)
            self.assertEqual(report(*args, "--viewer"), ("wbc", "strong"))
            viewer.assert_called_once()
            self.assertEqual(report(*args, "--dr-preset", "off"), ("off", "strong"))
            self.assertEqual(report(*args, "--vision-dr", "off"), ("wbc", "off"))

    def test_partial_reset_advances_both_random_streams_after_config_change(self):
        cfg = dict(dr_preset="wbc", vision_dr="strong", terrain="flat")
        reference = T1Env(seed=42, **cfg)
        first = reference.reset()
        expected = reference.reset()
        for field in ("depth", "proprio"):
            self.assertFalse(np.array_equal(first[field], expected[field]), field)
        with VectorEnv(2, cfg, 41) as envs:
            envs.reset()
            second = envs.reset_done([False, True], dict(cfg, wait_s=2.))
            for field in ("depth", "pose", "proprio"):
                np.testing.assert_array_equal(second[field][0], expected[field], err_msg=field)
