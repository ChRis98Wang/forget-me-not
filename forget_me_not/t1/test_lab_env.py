"""End-to-end checks for T1's optional kitless Newton solver and recurrent PPO."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import runner
from .curriculum import EpisodeTracker


class LabOptions(unittest.TestCase):
    def test_defaults_and_resume_guardrails(self):
        def config(*flags, ckpt=None):
            a = runner.parser(True).parse_args(["--device", "cpu", *flags])
            _, end, env, _ = runner.configure(a, ckpt or {}, True)
            return a, end, env
        lab = ("--engine", "isaaclab")
        a, end, env = config(*lab)
        self.assertEqual((a.workers, a.lab_graph, a.lab_tof, end), (0, False, "enhanced", 50000))
        self.assertEqual((env["camera"], env["vision_dr"]), ("tof_v25", "v25"))
        ckpt = dict(training=dict(engine="isaaclab", lab_tof="enhanced"), env=env)
        self.assertEqual(config("--resume", "a.pt", ckpt=ckpt)[0].engine, "isaaclab")
        for flags in (("--workers", "2"), ("--vision-dr", "deploy"), ("--camera", "tof_main"),
                      ("--lab-graph",)):
            with self.assertRaises(ValueError):
                config(*lab, *flags)
        for flags in (("--engine", "mjx-warp"), ("--lab-tof", "v25")):
            with self.assertRaisesRegex(ValueError, "init-from"):
                config("--resume", "a.pt", *flags, ckpt=ckpt)
        with self.assertRaisesRegex(ValueError, "init-from"):
            config(*lab, "--resume", "other.pt", ckpt={"env": env})


@unittest.skipUnless(importlib.util.find_spec("isaaclab_newton"), "Run ./t1.sh lab install first")
class LabRollout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_delayed_camera_partial_reset_and_graph(self):
        from .lab_env import LabEnv
        import warp as wp
        cfg = dict(camera="tof_v25", command_mode="waypoint", terrain="bridge", difficulty=1.,
                   stable=True, dr_preset="deploy", vision_dr="v25", adaptive_speed=True)
        env = LabEnv(2, cfg, 42, torch.device("cpu"), lab_tof_mode="enhanced")
        self.addCleanup(env.close)
        # Exercise the same graph recording and replay code on CPU Warp.
        env.physics.capture = True
        tracker = EpisodeTracker(2, cfg)
        first = env.reset()
        self.assertEqual(tuple(first["command"].shape), (2, 5))
        self.assertEqual(tuple(first["depth"].shape), (2, 42, 72))
        original = first["depth"].clone()
        for tick in range(1, 9):
            obs, info, done, _, ids = env.step_torch(torch.zeros(2, 12), tracker)
            self.assertFalse(done.any())
            self.assertTrue(torch.isfinite(info["reward"]).all())
            self.assertEqual(ids.tolist(), {5: [1], 8: [0]}.get(tick, []))
            if tick == 3:
                prev = obs["pose"].clone()
                other = obs["depth"][1].clone()
                new = env.reset_done(np.array([True, False]), cfg)
                torch.testing.assert_close(new["pose"][1], prev[1])
                torch.testing.assert_close(new["depth"][1], other)
                self.assertEqual(new["fresh"].tolist(), [True, False])
        self.assertIsNotNone(env.physics.graph)
        torch.testing.assert_close(wp.to_torch(env.physics.d.time), torch.tensor([.1, .16]))
        torch.testing.assert_close(first["depth"], original)

    def test_transient_epa_ends_only_one_world_and_does_not_bootstrap(self):
        import mujoco_warp as mjw
        import warp as wp
        from . import train
        from .policy import T1Policy
        model = T1Policy(command_mode="waypoint", camera="tof_v25")
        cfg = dict(camera="tof_v25", command_mode="waypoint", terrain="bridge", difficulty=0.,
                   stable=True, adaptive_speed=True)
        stream = train.Stream.start(model, 2, cfg, 42, engine="isaaclab", lab_graph=False)
        self.addCleanup(stream.envs.close)
        physics = stream.envs.physics
        from mujoco_warp._src import collision_convex, collision_driver
        from .lab_faults import EPA_EDGES, epa_workspace
        if hasattr(collision_convex, "MJ_MAX_EPAHORIZON"):
            with wp.ScopedDevice("cpu"), epa_workspace(collision_convex):
                scratch = collision_driver.prepare_collision_context(physics.wm, physics.d)
                self.assertGreaterEqual(scratch.epa_horizon.shape[1], EPA_EDGES)
        solve = physics._solve
        substep = 0

        def inject():
            nonlocal substep
            solve()
            if substep == 3:
                wp.to_torch(physics.d.overflow)[0] |= int(mjw.OverflowType.EPA_HORIZON)
            substep += 1

        physics._solve = inject
        initial, batch = train.collect(model, stream, 6, compact=True)
        self.assertEqual(batch["epa_reset"].nonzero().tolist(), [[0, 0]])
        self.assertEqual(batch["numeric_reset"].nonzero().tolist(), [[0, 0]])
        self.assertEqual(batch["done"].nonzero().tolist(), [[0, 0]])
        self.assertFalse(batch["timeout"][0, 0] or batch["success"][0, 0])
        self.assertEqual(batch["reward"][0, 0].item(), -8.)
        self.assertEqual(batch["bootstrap"][0, 0].item(), 0.)
        self.assertTrue(batch["fresh"][1, 0])
        self.assertFalse(batch["target_step"][1, 0].any())
        self.assertTrue(torch.isfinite(batch["returns"]).all())
        metrics = train.update(model, train.make_optimizer(model, 3.e-5), initial, batch, 1, packed=True)
        self.assertEqual((metrics["numeric_reset"], metrics["epa_reset"]), (1., 1.))

    def test_packed_ppo_save_and_resume(self):
        with TemporaryDirectory() as path:
            args = ["server", "--device", "cpu", "--engine", "isaaclab", "--no-tensorboard",
                    "--num-envs", "2", "--steps", "10", "--epochs", "1", "--iterations", "1",
                    "--challenge", "toys", "--direct-velocity", "--out", path]
            runner.main([*args, "--fresh"])
            runner.main(args)
            ckpt = torch.load(Path(path)/"latest.pt", map_location="cpu", weights_only=True)
            self.assertEqual(ckpt["iteration"], 2)
            self.assertEqual(ckpt["env"]["vision_steps"], 20)
            self.assertEqual(ckpt["training"]["lab_tof"], "enhanced")
            rows = (Path(path)/"metrics.jsonl").read_text().splitlines()
            self.assertEqual(len(rows), 2)
            for row in map(json.loads, rows):
                self.assertTrue(np.isfinite(row["loss"]))
                self.assertEqual((row["camera_frames"], row["ppo_steps"], row["numeric_reset"]), (4, 1, 0))

    def test_fmn_v3_fused_vision_and_ppo(self):
        with TemporaryDirectory() as path:
            runner.main(["server", "--fmn-toys", "--device", "cpu", "--engine", "isaaclab",
                         "--no-tensorboard", "--num-envs", "4", "--steps", "16", "--profile", "small",
                         "--iterations", "1", "--fresh", "--out", path])
            row = json.loads((Path(path)/"metrics.jsonl").read_text())
            self.assertEqual((row["level"], row["toy_count"], row["numeric_reset"]), (4, 16, 0))
            self.assertGreater(row["ppo_steps"], 0)
            self.assertEqual(row["ppo_planned_steps"], 8)
            self.assertLessEqual(row["first_minibatch_kl"], 1.e-4)
            for key in ("policy", "physics", "task", "observe"):
                self.assertGreater(row["stage_" + key + "_s"], 0.)
