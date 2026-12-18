"""Five-point commands in new runs, velocity transfers and strict resumes."""
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import runner
from .curriculum import CHALLENGES


class WaypointRunnerTests(unittest.TestCase):
    def test_server_defaults_and_resume(self):
        def configure(*flags, ckpt=None):
            args = runner.parser(True).parse_args(["--device", "cpu", *flags])
            return runner.configure(args, ckpt or {}, True)

        legacy = dict(iteration=21, env={"terrain": "flat"})
        for ckpt in (None, legacy):
            _, _, env, _ = configure(ckpt=ckpt)
            self.assertEqual(env["command_mode"], "velocity")
            self.assertFalse(env.get("stable", False))
        with self.assertRaisesRegex(ValueError, "--init-from"):
            configure("--waypoint", ckpt=legacy)
        _, _, env, course = configure("--command-mode", "waypoint")
        self.assertEqual(env["command_mode"], "waypoint")
        self.assertTrue(env["stable"] and course.stable)
        saved = dict(iteration=12, profile="small", env=env, curriculum=course.state())
        self.assertEqual(configure(ckpt=saved), (12, 10000, env, course))
        with self.assertRaisesRegex(ValueError, "--command-mode"):
            configure("--command-mode", "velocity", ckpt=saved)
        with self.assertRaisesRegex(ValueError, "--command-mode"):
            configure("--command-mode", "velocity", "--init-from", "waypoint.pt", ckpt=saved)

    def test_shortcut_directories(self):
        with TemporaryDirectory() as root, chdir(root), patch.object(runner, "run") as run:
            for terrain in CHALLENGES:
                runner.main([terrain])
                self.assertEqual(run.call_args.args[0].out, Path(f"runs/t1_{terrain}_1024"))
                for flags in (["--waypoint"], ["--command-mode", "waypoint"]):
                    runner.main([terrain, *flags])
                    args, server = run.call_args.args
                    self.assertTrue(server)
                    self.assertEqual(args.command_mode, "waypoint")
                    self.assertEqual(args.out, Path(f"runs/t1_{terrain}_waypoint_1024"))
                runner.main([terrain, "--waypoint", "--out", "custom"])
                self.assertEqual(run.call_args.args[0].out, Path("custom"))

    def test_inherit_mode_before_selecting_shortcut_path(self):
        with TemporaryDirectory() as root, chdir(root), patch.object(runner, "run") as run:
            torch.save(dict(env=dict(command_mode="waypoint")), "stairs.pt")
            runner.main(["bridge", "--init-from", "stairs.pt"])
            self.assertEqual(run.call_args.args[0].out, Path("runs/t1_bridge_waypoint_1024"))

    def test_cpu_transfer_and_auto_resume(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as root, chdir(root), redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            source = Path("runs/t1_stable_1024/latest.pt")
            source.parent.mkdir(parents=True)
            legacy = dict(iteration=42, profile="small", model=runner.T1Policy().state_dict(),
                          env=dict(terrain="stones", camera="tof_main", frequency=1.7))
            legacy["model"]["log_std"].fill_(-3.1)  # Distinguish a transfer from a random start.
            torch.save(legacy, source)
            flags = ["--device", "cpu", "--workers", "0", "--no-tensorboard", "--iterations", "1",
                     "--steps", "6", "--epochs", "1", "--num-envs", "2", "--minibatches", "1"]
            out = Path("runs/t1_stairs_waypoint_1024")
            for iteration in (1, 2):
                runner.main(["stairs", "--waypoint", *flags])
                state = torch.load(out/"latest.pt", weights_only=True)
                config = json.loads((out/f"config_{iteration-1}.json").read_text())
                self.assertEqual(config["env"]["command_mode"], "waypoint")
                self.assertEqual(state["env"]["command_mode"], "waypoint")
                self.assertEqual(state["env"]["frequency"], 1.7)
                self.assertEqual(state["curriculum"]["challenge"], "stairs")
                self.assertEqual((state["iteration"], state["total_samples"]), (iteration, 12*iteration))
                self.assertEqual(state["optimizer"]["state"][0]["step"].item(), iteration)
                torch.testing.assert_close(state["model"]["log_std"], legacy["model"]["log_std"],
                                           atol=1.e-3, rtol=0.)
            runner.main(["server", "--challenge", "toys", "--init-from", str(out/"latest.pt"),
                         "--out", "new", *flags])
            new = torch.load("new/latest.pt", weights_only=True)
            self.assertEqual((new["iteration"], new["env"]["command_mode"]), (1, "waypoint"))
            self.assertEqual(new["curriculum"]["challenge"], "toys")
            self.assertEqual(torch.load(source, weights_only=True)["iteration"], 42)
