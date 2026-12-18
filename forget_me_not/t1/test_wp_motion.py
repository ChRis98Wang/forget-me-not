"""Waypoint recovery under native MuJoCo and batched MJX-Warp."""
import importlib.util
import unittest

import mujoco
import numpy as np

from . import gait, waypoint
from .env import T1Env

CONFIG = dict(terrain="bridge", difficulty=0., camera="tof_main", command_mode="waypoint")


def final_tick(stage, index, x, y):
    env = T1Env(**CONFIG, seed=42)
    env.reset()
    env.stage, env.wp_index = stage, index
    env.data.qpos[:2] = [env.turn if x is None else x, y]
    mujoco.mj_forward(env.model, env.data)
    env.steps = env.max_steps - 1
    env.state = gait.GaitState(phase=.2)
    return env


class NativeRecoveryTests(unittest.TestCase):
    def test_recover_vs_wait(self):
        env = final_tick("back", 0, 0., .18)
        self.assertEqual(env.vx, 0.)
        _, _, term, timeout, info = env.step(np.zeros(12))
        self.assertTrue(timeout and not term and not info["success"])
        self.assertTrue(info["timeout_back"] and info["timeout_home"] and info["timeout_cross"])
        self.assertFalse(info["timeout_wait"] or info["timeout_out"])
        self.assertGreater(env.state.phase, .2)
        self.assertEqual(env.state.speed, 0.)
        self.assertFalse(info["stance"].all())

        env = final_tick("wait", 5, None, 0.)
        _, _, _, timeout, info = env.step(np.zeros(12))
        self.assertTrue(timeout and info["timeout_wait"])
        self.assertTrue(info["stance"].all())
        self.assertEqual(env.state.phase, .2)
        self.assertFalse(info["timeout_cross"] or info["timeout_home"])

    def test_timeout_stage_is_pre_action_and_success_has_priority(self):
        env = final_tick("out", 5, None, 0.)
        _, _, term, timeout, info = env.step(np.zeros(12))
        self.assertTrue(timeout and not term)
        self.assertEqual(env.stage, "wait")
        self.assertTrue(info["timeout_out"] and not info["timeout_wait"])
        env = final_tick("back", 0, 0., 0.)
        _, _, term, timeout, info = env.step(np.zeros(12))
        self.assertTrue(term and info["success"] and not timeout)
        self.assertFalse(any(info[k] for k in waypoint.TIMEOUT_KEYS))
        env = T1Env(terrain="bridge", stable=True)
        env.reset()
        _, _, _, _, info = env.step(np.zeros(12))
        self.assertTrue(set(info).isdisjoint(waypoint.TIMEOUT_KEYS))


@unittest.skipUnless(importlib.util.find_spec("mujoco.mjx") and importlib.util.find_spec("warp"),
                     "Optional MJX-Warp environment")
class WarpRecoveryTests(unittest.TestCase):
    def test_ik_numpy_jax(self):
        import jax
        from . import mjx_task
        states = [gait.GaitState(phase=.2, speed=speed) for speed in [0., 0., .06, -.06, .2]]
        recover = np.array([True, False, True, True, False])
        actions = np.random.default_rng(7).uniform(-1., 1., (len(states), 12)).astype(np.float32)
        ctrl, phase, speed, stance, lift = map(np.asarray, jax.jit(mjx_task.targets)(
            np.array([s.phase for s in states], np.float32), np.array([s.speed for s in states], np.float32),
            np.zeros(len(states), np.float32), actions, 1.65, .6, recovery=recover))
        for i, s in enumerate(states):
            state = gait.advance(s, 0., 1.65, recovery=bool(recover[i]))
            np.testing.assert_allclose([phase[i], speed[i]], [state.phase, state.speed], atol=1.e-6)
            np.testing.assert_allclose(ctrl[i], gait.targets(state, actions[i]), atol=2.e-6)
            np.testing.assert_array_equal(stance[i], gait.clock(state)[0])
            np.testing.assert_allclose(lift[i], gait.clock(state)[1], atol=1.e-6)

    def test_warp_compares_moving_wait_and_recovery_in_same_step(self):
        import torch
        from .policy import T1Policy
        from .train import Stream
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        model = T1Policy(command_mode="waypoint", camera="tof_main").to(device)
        stream = Stream.start(model, 3, CONFIG, 42, engine="mjx-warp")
        batch = stream.envs
        self.addCleanup(batch.close)
        xy = [[0., 0.], [batch.task.turn, 0.], [0., .18]]
        batch.data = batch.data.replace(qpos=batch.data.qpos.at[:, :2].set(np.array(xy, np.float32)))
        state = batch.state
        state.update(phase=state["phase"].at[:].set(.2),
                     stage=state["stage"].at[:].set(np.array([0, 1, 2], np.int32)),
                     wp_index=state["wp_index"].at[:].set(np.array([1, 5, 0], np.int32)),
                     steps=state["steps"].at[:].set(int(batch.task.limits[0])-1))
        state["wp_command"] = batch.task.observe(batch.data, state)["command"]
        _, info, done, timeouts, _ = batch.step_torch(torch.zeros((3, 12), device=device), stream.tracker)
        self.assertTrue(done.all() and timeouts.all())
        self.assertEqual(info["timeout_out"].tolist(), [True, False, False])
        self.assertEqual(info["timeout_wait"].tolist(), [False, True, False])
        for key in ("timeout_back", "timeout_home", "timeout_cross"):
            self.assertEqual(info[key].tolist(), [False, False, True])
        np.testing.assert_allclose(np.asarray(batch.state["phase"]), [.233, .2, .233], atol=1.e-6)
        np.testing.assert_allclose(np.asarray(batch.state["speed"]), [.02, 0., 0.], atol=1.e-6)
        self.assertTrue(torch.isfinite(info["reward"]).all())
