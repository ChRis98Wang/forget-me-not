"""Transfer trained actors to new courses without leaking optimizer or curriculum state."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import runner
from .curriculum import CHALLENGES, Curriculum, EpisodeTracker


class ChallengeTests(unittest.TestCase):
    def test_stair_levels_and_hysteresis(self):
        for terrain in ("stairs", "bridge"):
            course = Curriculum(challenge=terrain, window=100)
            env = {}
            for level in range(19):
                course.apply(env)
                self.assertEqual((env["terrain"], env["difficulty"]), (terrain, level/10))
                stats = EpisodeTracker(1, env, course).metrics()
                self.assertEqual(stats["stair_height_cm"], level + 2)
                self.assertEqual(stats["promotion_threshold"], .65)
                course.record(100, 65)
                self.assertEqual(course.level, level)
                course = Curriculum(**course.state())
                course.record(100, 65)
            self.assertEqual(course.level, 18)
            course.record(100, 19)
            self.assertEqual(course.level, 18)
            course.record(100, 0)
            self.assertEqual(course.level, 17)
            with self.assertRaises(ValueError):
                Curriculum(level=19, challenge=terrain)

    def test_promotion_requires_consecutive_qualifying_windows(self):
        for name in CHALLENGES:
            c = Curriculum(challenge=name, window=100)
            for n in (65, 64, 65):
                c.record(100, n)
            self.assertEqual((c.level, c.streak), (0, 1))
            c.record(99, 64)
            self.assertEqual(c.level, 0)
            c.record(1, 1)
            self.assertEqual((c.level, c.streak), (1, 0))
        for name in (None, "toys"):
            with self.assertRaises(ValueError):
                Curriculum(challenge=name, level=11)

    def test_toy_promotion_uses_clean_wins_and_preserves_arrival_metrics(self):
        course = Curriculum(challenge="toys", window=20)
        tracker = EpisodeTracker(20, {"terrain": "toys"}, course)
        infos = [dict(stage="back", progress=.8, success=i < 4, arrived=i < 13, gentle=i < 10)
                 for i in range(20)]
        for _ in range(2):
            tracker.step(np.ones(20), np.ones(20, bool), infos)
        result = tracker.metrics()
        self.assertEqual(result["success_rate"], .20)
        self.assertEqual(result["arrival_rate"], .65)
        self.assertEqual(result["gentle_rate"], .50)
        self.assertEqual(result["last_window_rate"], .20)
        self.assertEqual(result["last_window_arrival_rate"], .65)
        self.assertEqual(result["last_window_gentle_rate"], .50)
        self.assertEqual((course.level, result["promotion_streak"]), (0, 0))
        # A stale positive streak saved under the former dual gate must not count.
        course = Curriculum(**dict(course.state(), streak=1))
        course.record(20, 13, 19, 15)
        self.assertEqual(course.level, 0)
        course = Curriculum(**course.state())
        course.record(20, 13, 19, 15)
        self.assertEqual(course.level, 1)
        for _ in range(2):
            course.record(20, 0, 13, 9)
        self.assertEqual(course.level, 1)  # Low clean rate alone does not demote.
        course.record(20, 0, 3, 0)
        course.record(20, 0, 3, 0)
        self.assertEqual(course.level, 0)

    def test_configure_fixed_and_weight_transfer(self):
        ckpt = dict(iteration=8540, profile="paper", total_samples=558000000,
                    env=dict(terrain="stones", stable=True, camera="tof_main", frequency=1.77),
                    curriculum=Curriculum(level=10, stable=True).state(),
                    training=dict(lr=.001, num_envs=1024, minibatches=8, seed=4321))
        for terrain in runner.TRAIN_CHALLENGES:
            args = runner.parser(True).parse_args(["--device", "cpu", "--init-from", "src.pt",
                                                   "--challenge", terrain])
            start, end, env, course = runner.configure(args, ckpt, True)
            self.assertEqual((start, end, course.level, course.attempts, course.window), (0, 10000, 0, 0, 2048))
            self.assertEqual((env["terrain"], env["difficulty"], args.profile), (terrain, 0., "paper"))
            self.assertEqual((args.num_envs, args.lr, args.minibatches, args.seed), (32, 3.e-5, 1, 42))
            self.assertEqual((env["camera"], env["frequency"], env["stable"]), ("tof_main", 1.77, True))
            args = runner.parser(True).parse_args(["--device", "cpu", "--terrain", terrain, "--difficulty", ".6"])
            _, _, env, course = runner.configure(args, {}, True)
            self.assertEqual((env["terrain"], env["difficulty"], course), (terrain, .6, None))

    def test_transfer_then_resume_and_protect_old_directory(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            src, dst = Path(root)/"old", Path(root)/"new"
            base = ["server", "--device", "cpu", "--workers", "0", "--no-tensorboard",
                    "--iterations", "1", "--steps", "6", "--epochs", "1", "--num-envs", "2"]
            runner.main(base + ["--out", str(src), "--stable", "--start-level", "10", "--seed", "87"])
            old = src/"latest.pt"
            with self.assertRaises(SystemExit):
                runner.main(base + ["--out", str(src), "--challenge", "bridge"])
            new = base + ["--out", str(dst), "--challenge", "bridge"]
            with self.assertRaises(SystemExit):
                runner.main(new + ["--resume", str(old)])
            runner.main(new + ["--init-from", str(old)])
            latest = dst/"latest.pt"
            first = torch.load(latest, weights_only=True)
            self.assertEqual((first["iteration"], first["total_samples"]), (1, 12))
            self.assertEqual((first["curriculum"]["level"], first["curriculum"]["challenge"]), (0, "bridge"))
            self.assertEqual(first["training"]["seed"], 42)
            self.assertEqual(first["optimizer"]["state"][0]["step"].item(), 1)
            with self.assertRaises(SystemExit):
                runner.main(new + ["--init-from", str(old)])
            with self.assertRaises(SystemExit):
                runner.main(base + ["--out", str(dst), "--challenge", "toys"])
            runner.main(new)
            second = torch.load(latest, weights_only=True)
            self.assertEqual((second["iteration"], second["total_samples"]), (2, 24))
            self.assertEqual(second["optimizer"]["state"][0]["step"].item(), 2)
            self.assertEqual(second["curriculum"], first["curriculum"])
            self.assertEqual(torch.load(old, weights_only=True)["curriculum"]["level"], 10)

    def test_shortcut_initializes_then_inherits(self):
        from unittest.mock import patch
        with TemporaryDirectory() as folder:
            with patch.object(runner, "run") as run:
                runner.main(["toys", "--out", folder])
                args, server = run.call_args.args
                self.assertTrue(server)
                self.assertEqual(args.challenge, "toys")
                self.assertEqual(args.init_from, Path("runs/t1_stable_1024/latest.pt"))
                self.assertEqual((args.num_envs, args.batch_envs, args.minibatches), (1024, 32, 8))
                (Path(folder)/"latest.pt").touch()
                runner.main(["toys", "--out", folder])
                args, _ = run.call_args.args
                self.assertIsNone(args.init_from)
                self.assertIsNone(args.num_envs)


class RetiredStairsTests(unittest.TestCase):
    def test_standalone_training_is_not_an_option(self):
        self.assertEqual(runner.TRAIN_CHALLENGES, ("bridge", "toys"))
        for argv in (["stairs"], ["stairs-velocity", "--challenge", "stairs"],
                     ["server", "--challenge", "stairs"], ["train", "--terrain", "stairs"],
                     ["toys-velocity", "--challenge", "bridge"]):
            with self.subTest(argv=argv), redirect_stderr(StringIO()) as log, self.assertRaises(SystemExit):
                runner.main(argv)
            self.assertIn("bridge" if argv[0] != "toys-velocity" else "toys", log.getvalue())

    def test_explicit_and_implicit_resume_fail_before_writing_metrics(self):
        with TemporaryDirectory() as folder:
            old = Path(folder) / "latest.pt"
            for state in (dict(env=dict(terrain="stairs")),
                          dict(env=dict(terrain="stairs", stair_velocity=True), curriculum=dict(challenge="stairs")),
                          dict(env=dict(command_mode="waypoint"), curriculum=dict(challenge="stairs"))):
                torch.save(state, old)
                for flags in ([], ["--resume", str(old)]):
                    with self.subTest(flags=flags), redirect_stderr(StringIO()) as log, self.assertRaises(SystemExit):
                        runner.main(["server", "--device", "cpu", "--out", folder, *flags])
                    self.assertIn("bridge", log.getvalue())
                    self.assertIn(f"--init-from {old} --out", log.getvalue())
                    self.assertEqual(torch.load(old, weights_only=True), state)
                    self.assertFalse((old.parent / "metrics.jsonl").exists())

    def test_old_stair_weights_can_initialize_new_bridge_runs(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            for command, mode in (("stairs-velocity", "velocity"), ("bridge", "waypoint")):
                src = Path(root) / f"{mode}.pt"
                out = Path(root) / command
                env = dict(terrain="stairs", command_mode=mode, stable=True, stair_velocity=mode == "velocity")
                source = dict(profile="small", iteration=999, env=env, curriculum=dict(challenge="stairs", level=9),
                              model=runner.T1Policy(command_mode=mode).state_dict())
                torch.save(source, src)
                runner.main([command, "--init-from", str(src), "--out", str(out), "--device", "cpu",
                             "--workers", "0", "--no-tensorboard", "--iterations", "1", "--num-envs", "2",
                             "--epochs", "1", "--steps", "6", "--minibatches", "1"])
                state = torch.load(out / "latest.pt", weights_only=True)
                self.assertEqual((state["iteration"], state["curriculum"]["level"]), (1, 0))
                self.assertEqual((state["env"]["terrain"], state["env"]["command_mode"]), ("bridge", mode))
                self.assertEqual(state["env"].get("stair_velocity", False), mode == "velocity")
                self.assertEqual(torch.load(src, weights_only=True)["iteration"], 999)
