"""Exercise the speed-command shortcut, checkpoint isolation and real PPO restarts."""
from contextlib import chdir, redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import torch

from . import runner


class StairVelocityRunnerTests(unittest.TestCase):
    def test_scratch_defaults_and_directories(self):
        with TemporaryDirectory() as tmp, chdir(tmp), patch.object(runner, "run") as run:
            for terrain, shortcut in (("bridge", "stairs-velocity"), ("toys", "toys-velocity")):
                runner.main([shortcut, "--device", "cpu"])
                args, server = run.call_args.args
                start, end, env, course = runner.configure(args, {}, server)
                self.assertEqual(end, 50000)
                self.assertTrue(server and args.stair_velocity and args.stable)
                self.assertEqual(args.out, Path(f"runs/t1_{terrain}_velocity_1024"))
                self.assertEqual((args.resume, args.init_from), (None, None))
                self.assertEqual((args.profile, args.replay, args.lr), ("paper", "packed", 3.e-5))
                self.assertEqual((args.num_envs, args.steps, args.batch_envs, args.minibatches, args.epochs),
                                 (1024, 64, 32, 8, 3))
                self.assertEqual((start, course.challenge, course.level, course.window), (0, terrain, 0, 2048))
                self.assertTrue(env["stair_velocity"] and env["stable"])
                self.assertEqual((env["command_mode"], env["terrain"]), ("velocity", terrain))
                self.assertEqual((env["forward_cap"], env["reverse_cap"], env["adaptive_speed"]), (.4, .3, True))
                self.assertEqual((env["dr_preset"], env["vision_dr"], env["camera"]), ("deploy", "v25", "tof_v25"))

    def test_explicit_server_or_train(self):
        for server in (False, True):
            for task, level in (("bridge", 18), ("toys", 10)):
                for alias in ("--direct-velocity", "--stair-velocity"):
                    args = runner.parser(server).parse_args(["--device", "cpu", "--challenge", task, alias,
                                                             "--speed", ".16", "--start-level", str(level)])
                    _, _, env, course = runner.configure(args, {}, server)
                    self.assertTrue(env["stair_velocity"] and course.stable)
                    self.assertEqual((env["speed"], env["difficulty"], course.level), (.16, level/10, level))

    def test_server_target_inherits_mode_and_honors_count_flags(self):
        def configure(ckpt, *flags):
            args = runner.parser(True).parse_args(["--device", "cpu", *flags])
            return runner.configure(args, ckpt, True)

        _, _, env, course = configure({}, "--stair-velocity", "--challenge", "bridge")
        saved = dict(iteration=10000, profile="paper", env=env, curriculum=course.state())
        self.assertEqual(configure(saved)[:2], (10000, 50000))
        self.assertEqual(configure(saved, "--until", "60000")[:2], (10000, 60000))
        self.assertEqual(configure(saved, "--iterations", "3")[:2], (10000, 10003))
        self.assertEqual(configure({}, "--challenge", "bridge")[1], 10000)

    def test_reject_mixed_modes_and_legacy_resume(self):
        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stderr(StringIO()):
            for flags in (["--waypoint"], ["--command-mode", "waypoint"], ["--challenge", "toys"],
                          ["--terrain", "flat"], ["--no-curriculum"], ["--fresh", "--init-from", "old.pt"]):
                with self.subTest(flags=flags), self.assertRaises(SystemExit):
                    runner.main(["stairs-velocity", "--device", "cpu", *flags])
            legacy = dict(profile="paper", env=dict(terrain="bridge", stable=True),
                          curriculum=dict(challenge="bridge", stable=True))
            for flags, source in [
                (["--resume", "a.pt"], legacy),
                (["--init-from", "a.pt"], dict(legacy, env=dict(command_mode="waypoint"))),
                (["--terrain", "toys"], {}),
                ([], {}),
            ]:
                args = runner.parser(True).parse_args(["--stair-velocity", "--device", "cpu", *flags])
                with self.subTest(flags=flags), self.assertRaises(ValueError):
                    runner.configure(args, source, True)

    def test_actual_shortcut_start_transfer_and_auto_resume(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        with TemporaryDirectory() as tmp, chdir(tmp), redirect_stderr(StringIO()), redirect_stdout(StringIO()):
            src = Path("runs/t1_stable_1024/latest.pt")
            src.parent.mkdir(parents=True)
            cmd = ["stairs-velocity", "--device", "cpu", "--workers", "0", "--no-tensorboard",
                   "--iterations", "1"]
            small = ["--num-envs", "2", "--epochs", "1", "--steps", "6", "--minibatches", "1"]
            src.write_bytes(b"must never be loaded implicitly")
            runner.main([*cmd, "--profile", "small", "--fresh", *small])
            latest = Path("runs/t1_bridge_velocity_1024/latest.pt")
            with self.assertRaises(SystemExit):
                runner.main([*cmd, "--fresh"])
            runner.main(cmd)
            ckpt = torch.load(latest, weights_only=True)
            self.assertEqual((ckpt["iteration"], ckpt["total_samples"], ckpt["env"]["vision_steps"]), (2, 24, 12))
            self.assertEqual(ckpt["optimizer"]["state"][0]["step"].item(), 2)
            self.assertEqual((ckpt["training"]["lr"], ckpt["profile"]), (3.e-5, "small"))
            self.assertTrue(ckpt["env"]["stair_velocity"])
            with self.assertRaises(SystemExit):
                runner.main(["toys-velocity", *cmd[1:], "--resume", str(latest)])

            legacy = dict(profile="small", env=dict(terrain="stones", camera="tof_main", stable=True),
                          model=runner.T1Policy().state_dict(), iteration=10000)
            legacy["model"]["log_std"].fill_(-3.)
            torch.save(legacy, src)
            cmd[0] = "toys-velocity"
            runner.main([*cmd, "--init-from", str(src), *small])
            transfer = Path("runs/t1_toys_velocity_1024/latest.pt")
            ckpt = torch.load(transfer, weights_only=True)
            self.assertEqual((ckpt["iteration"], ckpt["curriculum"]["level"]), (1, 0))
            self.assertEqual((ckpt["training"]["lr"], ckpt["env"]["vision_steps"]), (2.e-5, 6))
            torch.testing.assert_close(ckpt["model"]["log_std"], legacy["model"]["log_std"], atol=1.e-3, rtol=0.)
            runner.main([*cmd, "--resume", str(transfer)])
            self.assertEqual(torch.load(transfer, weights_only=True)["iteration"], 2)
            self.assertEqual(torch.load(src, weights_only=True)["iteration"], 10000)
            self.assertEqual(torch.load(latest, weights_only=True)["env"]["terrain"], "bridge")
            self.assertEqual(ckpt["env"]["terrain"], "toys")
