"""Install the optional MJX environment to exercise actual Warp steps on CPU or CUDA."""
import importlib.util
import unittest

import numpy as np
import torch

from . import gait, runner, train
from .env import T1Env
from .policy import T1Policy


class PhysicsOptions(unittest.TestCase):
    def test_worker_validation(self):
        def config(*args):
            opts = runner.parser(True).parse_args(["--device", "cpu", *args])
            runner.configure(opts, {}, True)
            return opts

        self.assertEqual(config().engine, "mujoco")
        self.assertEqual(config("--engine", "mjx-warp").workers, 0)
        with self.assertRaises(ValueError):
            config("--engine", "mjx-warp", "--workers", "2")


@unittest.skipUnless(importlib.util.find_spec("mujoco.mjx") and importlib.util.find_spec("warp"),
                     "Install with ./t1.sh install mjx")
class WarpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        from . import mjx_task
        cls.jax, cls.task = jax, mjx_task

    def test_trot_ik_and_reverse(self):
        states = [gait.GaitState(.1, .2), gait.GaitState(.7, -.1), gait.GaitState(.55, 0.),
                  gait.GaitState(.21, .02)]
        vx = np.array([.2, -.2, 0, 0], np.float32)
        actions = np.random.default_rng(42).uniform(-1, 1, (4, 12)).astype(np.float32)
        outputs = self.jax.jit(self.task.targets)(
            np.array([s.phase for s in states], np.float32), np.array([s.speed for s in states], np.float32),
            vx, actions, 1.65, .60)
        ctrl, phase, speed, stance, lift = map(np.asarray, outputs)
        for i, initial in enumerate(states):
            state = gait.advance(initial, vx[i])
            np.testing.assert_allclose([phase[i], speed[i]], [state.phase, state.speed], atol=1e-6)
            np.testing.assert_allclose(ctrl[i], gait.targets(state, actions[i]), atol=2e-6)
            np.testing.assert_array_equal(stance[i], gait.clock(state)[0])
            np.testing.assert_allclose(lift[i], gait.clock(state)[1], atol=1e-6)

    def test_real_warp_mixed_terrain_reset_and_ppo(self):
        torch.manual_seed(42)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        cfg = dict(terrain="stones", camera="tof_main", approach_m=.5, difficulty=.55)
        policy = T1Policy().to(device)
        s = train.Stream.start(policy, 2, cfg, 42, engine="mjx-warp")
        env = s.envs
        self.addCleanup(env.close)
        self.assertEqual(env.model.impl.value, "warp")
        self.assertEqual(s.obs["depth"].device, device)
        for i in range(2):
            ref = T1Env(seed=42+i, **cfg).reset()
            for k in ("depth", "height", "proprio", "pose", "command"):
                np.testing.assert_allclose(s.obs[k][i].cpu().numpy(), ref[k], atol=2.e-5, err_msg=k)
        # Force a timeout in world zero only. The new episode switches to flat,
        # while world one retains its own terrain, memory, and camera phase.
        env.state["steps"] = env.state["steps"].at[0].set(int(env.task.limits[1]) - 1)
        s.tracker.config["terrain"] = "flat"
        initial, batch = train.collect(policy, s, 9, compact=True)
        self.assertTrue(batch["timeout"][0, 0])
        self.assertFalse(batch["done"][:, 1].any())
        self.assertEqual(batch["fresh"][:, 0].nonzero().flatten().tolist(), [0, 1, 6])
        self.assertEqual(batch["fresh"][:, 1].nonzero().flatten().tolist(), [0, 5])
        self.assertEqual(env.stones.tolist(), [False, True])
        np.testing.assert_allclose(np.asarray(env.data.geom_xpos[:, env.floor, 2]), [0., -.24], atol=1.e-6)
        np.testing.assert_allclose(np.asarray(env.data.time), [.16, .18], atol=1.e-6)
        self.assertFalse(batch["target_step"][1, 0].any())
        self.assertTrue(torch.isfinite(batch["bootstrap"]).all())
        flat = T1Env(terrain="flat", camera="tof_main").reset()["depth"]
        np.testing.assert_allclose(batch["depth_frames"][1, 0].cpu().numpy(), flat, atol=2.e-5)
        metrics = train.update(policy, train.make_optimizer(policy, 1.e-4), initial, batch, 1, packed=True)
        self.assertTrue(np.isfinite(list(metrics.values())).all())
        self.assertEqual(metrics["timeouts"], 1.)
        self.assertGreater(metrics["gait_match"], 0.)

    def test_route_reset(self):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        cfg = dict(terrain="flat", camera="tof_main", stable=True)
        s = train.Stream.start(T1Policy().to(device), 2, cfg, 42, engine="mjx-warp")
        self.addCleanup(s.envs.close)
        for i in range(2):
            ref = T1Env(seed=42+i, **cfg).reset()
            for k in ("pose", "command"):
                np.testing.assert_allclose(s.obs[k][i].cpu().numpy(), ref[k], atol=1.e-5)
        reset = s.envs.reset_done(np.array([True, False]), cfg)
        torch.testing.assert_close(reset["pose"][1], s.obs["pose"][1])
        self.assertFalse(torch.equal(reset["pose"][0], s.obs["pose"][0]))

    def test_isolate_nan_and_continue(self):
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import jax.numpy as jnp

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        policy = T1Policy().to(device)
        cfg = dict(terrain="stones", stable=True, camera="tof_main", difficulty=0.)
        s = train.Stream.start(policy, 2, cfg, 7, engine="mjx-warp")
        env = s.envs
        self.addCleanup(env.close)
        finish = env.task.finish

        def inject(*args):
            state, metrics, progress = finish(*args)
            # Trigger only on the first step of the first world.
            reward = metrics["reward"]
            metrics["reward"] = reward.at[0].set(jnp.where(
                args[0].time[0] < .03, jnp.nan, reward[0]))
            return state, metrics, progress

        env.task.finish = inject
        with TemporaryDirectory() as folder:
            env.fault_log = Path(folder)/"faults.jsonl"
            with self.assertRaisesRegex(FloatingPointError, "Too many"):
                train.collect(policy, s, 5, compact=True)
            event = json.loads(env.fault_log.read_text().splitlines()[0])
            self.assertEqual(event["fields"], ["reward"])
            self.assertEqual(event["env"], 0)
            env.fault_log = None

    def test_divergent_velocity_and_invalid_policy(self):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        policy = T1Policy().to(device)
        cfg = dict(terrain="stones", stable=True, camera="tof_main", difficulty=0.)
        s = train.Stream.start(policy, 2, cfg, 7, engine="mjx-warp")
        env = s.envs
        self.addCleanup(env.close)
        env.data = env.data.replace(qvel=env.data.qvel.at[0, 0].set(2000.))
        initial, batch = train.collect(policy, s, 8, compact=True)
        self.assertTrue(batch["done"][0, 0])
        self.assertFalse(batch["timeout"][0, 0])
        self.assertEqual(batch["reward"][0, 0].item(), -8.)
        self.assertEqual(batch["bootstrap"][0, 0].item(), 0.)
        self.assertFalse(batch["done"][:, 1].any())
        self.assertFalse(batch["target_step"][1, 0].any())
        self.assertTrue(batch["fresh"][1, 0])
        self.assertTrue(torch.isfinite(batch["returns"]).all())
        metrics = train.update(policy, train.make_optimizer(policy, 3.e-5), initial, batch, 1, packed=True)
        self.assertEqual(metrics["numeric_reset"], 1.)
        self.assertTrue(np.isfinite(list(metrics.values())).all())
        with self.assertRaisesRegex(FloatingPointError, "policy action"):
            env.step_torch(torch.full((2, 12), float("nan"), device=device), s.tracker)
