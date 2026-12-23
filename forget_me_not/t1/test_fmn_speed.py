"""Fast toy waypoint references in MuJoCo, MJX, and the inference controller."""
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np
import torch

from . import gait, waypoint
from .env import T1Env
from .inference import T1Controller
from .policy import T1Policy


CFG = dict(terrain="toys", command_mode="waypoint", adaptive_speed=True, speed=.20,
           frequency=1.65, duty=.60, approach_m=.5, difficulty=.4, waypoint_forward_cap=1.)


def target(cmd, previous=1., upright=1., cap=1.):
    cruise = waypoint.cruise(np, cmd, .20, upright, previous=previous, forward_cap=cap)
    return waypoint.gait_speed(np, cmd, cruise)


class FastWaypointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_fast_approach_brakes_before_the_gate(self):
        state, distance, peak = gait.GaitState(), .83, 0.
        # Ideal reference tracking only. Physics can have a different velocity.
        for i in range(150):
            cmd = np.array([distance, 0., 0., 1., 20.-i*gait.DT], dtype=np.float32)
            previous = state.speed
            state = gait.advance(state, target(cmd, previous), fast=True)
            self.assertLessEqual(abs(state.speed-previous), gait.FAST_ACCEL*gait.DT+1.e-6)
            peak = max(peak, state.speed)
            distance -= state.speed*gait.DT
            if distance <= waypoint.RADIUS:
                break
        self.assertLessEqual(distance, waypoint.RADIUS)
        self.assertAlmostEqual(peak, 1.)
        self.assertAlmostEqual(state.speed, .20, places=5)
        self.assertAlmostEqual(gait.cadence(np, peak, 1.65), 3.5)

    def test_forward_only_and_opt_in(self):
        forward = np.array([.83, 0., 0., 1., 12.])
        self.assertAlmostEqual(target(forward, cap=None), .28)
        self.assertAlmostEqual(target(forward, cap=.6), .6)
        self.assertAlmostEqual(target(forward, upright=.9), .20)
        self.assertAlmostEqual(target(forward + [0., .2, 0., 0., 0.]), .20)
        self.assertAlmostEqual(target(np.array([.83, 0., 0., 1., .2])), .20)
        self.assertEqual(target(np.array([.83, 0., 0., 1., 0.])), 0.)
        for d in (-.83, -.18, -.09, -.02):
            reverse = np.array([d, 0., 0., 1., 12.])
            self.assertEqual(target(reverse), target(reverse, cap=None))
        state = gait.advance(gait.GaitState(.12, -.24), -.24, fast=True)
        old = gait.advance(gait.GaitState(.12, -.24), -.24)
        self.assertEqual(state.phase, old.phase)
        np.testing.assert_array_equal(gait.reference(state), gait.reference(old))
        with self.assertRaises(ValueError):
            gait.advance(old, 1.)
        with self.assertRaises(ValueError):
            gait.advance(old, 1.01, fast=True)
        with self.assertRaises(ValueError):
            T1Env(**dict(CFG, waypoint_forward_cap=1.01))
        self.assertIsNone(T1Env(**dict(CFG, terrain="bridge")).waypoint_forward_cap)

    @torch.inference_mode()
    def test_native_matches_five_dimensional_checkpoint(self):
        torch.manual_seed(245)
        actor = T1Policy("small", "waypoint").eval()
        actor.enable_fmn_toys()
        env = T1Env(**CFG, seed=45)
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"fast.pt"
            torch.save(dict(model=actor.state_dict(), profile="small", env=CFG,
                            training=dict(fmn_toys=True)), path)
            ctrl = T1Controller.from_checkpoint(path)
        self.assertEqual(ctrl.waypoint_forward_cap, 1.)
        self.assertEqual(ctrl.policy.command_dim, 5)
        env.reset()
        data = env.data
        env.path[:, 1] = 0.
        data.qpos[1] = 0.
        data.qpos[3:7] = [1., 0., 0., 0.]
        mujoco.mj_forward(env.model, data)
        obs = env._observe()
        memory = actor.initial(1)
        peak = 0.
        for i in range(44):
            self.assertEqual(obs["command"].shape, (5,))
            args = [torch.as_tensor(obs[k])[None] for k in ("proprio", "command", "depth", "fresh")]
            mean, memory, _ = actor.act(*args, memory)
            angles = ctrl.step(time_s=i*gait.DT, omega=data.qvel[3:6],
                               gravity=-data.xmat[env._base].reshape(3, 3)[2],
                               q=data.qpos[env._q], qd=data.qvel[env._qd], command=obs["command"],
                               depth_m=obs["depth"], depth_time_s=(i-i%5)*gait.DT)
            obs, *_ = env.step(mean[0].numpy())
            self.assertEqual(ctrl.state, env.state)
            np.testing.assert_array_equal(angles, data.ctrl)
            peak = max(peak, ctrl.state.speed)
        self.assertGreater(peak, .5)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "Optional JAX backend")
    def test_jax_fast_clock_and_ik_match_native(self):
        import jax
        import jax.numpy as jnp
        from . import mjx_task

        def step(phase, speed, cmd, actions, frequency):
            cruise = waypoint.cruise(jnp, cmd, .20, 1., previous=speed, forward_cap=1.)
            vx = waypoint.gait_speed(jnp, cmd, cruise)
            return mjx_task.targets(phase, speed, vx, actions, frequency, .6, fast=True)

        run = jax.jit(step)
        phase = np.array([.0134, .2176], np.float32)
        speed = np.zeros_like(phase)
        states = [gait.GaitState(float(p)) for p in phase]
        actions = np.random.default_rng(22).uniform(-.1, .1, (2, 12)).astype(np.float32)
        for tick in range(82):
            distance = .83 if tick < 42 else .02
            cmd = np.array([[distance, 0., 0., 1., 5.], [-.83, 0., 0., 1., 5.]], np.float32)
            ctrl, phase, speed, stance, lift = map(np.asarray, run(phase, speed, cmd, actions, 1.65))
            for i, s in enumerate(states):
                states[i] = state = gait.advance(s, target(cmd[i], s.speed), fast=True)
                np.testing.assert_allclose([phase[i], speed[i]], [state.phase, state.speed], atol=3.e-6)
                np.testing.assert_allclose(ctrl[i], gait.targets(state, actions[i]), atol=2.e-5)
                np.testing.assert_array_equal(stance[i], gait.clock(state)[0])
                np.testing.assert_allclose(lift[i], gait.clock(state)[1], atol=2.e-6)
