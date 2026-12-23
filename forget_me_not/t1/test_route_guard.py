"""Opt-in route shaping stays separate from commands, contacts and success."""
import importlib.util
import unittest

import mujoco
import numpy as np

from . import gait, waypoint
from .env import T1Env


def scenario(y=0., lateral=0., yaw=0., spin=0., stage=0):
    path = waypoint.make_path("flat", 4.15, None, None)
    index = 0 if stage == 2 else 1
    before = np.array([path[index, 0] - (1-stage)*.60, y])
    velocity = np.array([.20*(1-stage), lateral, 0., 0., 0., spin])
    c, s = np.cos(yaw), np.sin(yaw)
    rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
    return path, index, stage, before, before+velocity[:2]*gait.DT, rotation, velocity, .20


def adjustment(*args, **kwargs):
    data = scenario(*args, **kwargs)
    base = waypoint.tracking(np, *data, challenge=True, toy_corridor=True)
    guarded = waypoint.tracking(np, *data, challenge=True, toy_corridor=True, route_guard=True)
    np.testing.assert_array_equal(base[:3], guarded[:3])
    return guarded[3] - base[3]


class RouteGuardTests(unittest.TestCase):
    def test_corridor_and_exit_direction(self):
        for stage in (0, 2):
            for side in (-1, 1):
                for speed in (-.15, 0., .15):
                    self.assertEqual(adjustment(.12*side, speed, stage=stage), 0.)
                self.assertAlmostEqual(adjustment(.20*side, -.15*side, stage=stage), .12)
                self.assertAlmostEqual(adjustment(.20*side, .15*side, stage=stage), -.12)
                self.assertAlmostEqual(adjustment(.30*side, -.15*side, stage=stage), .12)
                self.assertAlmostEqual(adjustment(.30*side, .15*side, stage=stage),
                                       -.12 - .35*(.303-.26)/.16)
                self.assertEqual(adjustment(.39*side, 0., stage=stage), 0.)
                self.assertAlmostEqual(adjustment(yaw=.9*side, spin=-side, stage=stage), 0.)
                self.assertAlmostEqual(adjustment(yaw=.9*side, spin=side, stage=stage),
                                       -.35*(.8-np.cos(.9))/.3)
                self.assertAlmostEqual(adjustment(.41*side, 2.*side, 1.1*side, 5.*side, stage), -.82)
        # No approach bonus while waiting.
        self.assertEqual(adjustment(.20, -.15, stage=1), 0.)

    def test_angular_rate_matches_free_joint_projection(self):
        env = T1Env(terrain="toys", command_mode="waypoint", toy_corridor=True, route_guard=True)
        env.reset()
        m, d = env.model, env.data
        # Compose a non-planar orientation well inside the angular warning zone.
        mujoco.mju_euler2Quat(d.qpos[3:7], np.array([.86, .25, .3]), "ZYX")
        d.qvel[3:6] = [.1, .3, .2]
        mujoco.mj_forward(m, d)
        r = d.xmat[env._base].reshape(3, 3).copy()
        self.assertTrue(.5 < r[0, 0] < .8)
        delta = waypoint._route_guard(np, np.zeros(2), np.zeros(2), np.array([1., 0.]),
                                      0., True, r, d.qvel)
        dt = 1.e-7
        mujoco.mj_integratePos(m, d.qpos, d.qvel, dt)
        mujoco.mj_forward(m, d)
        rate = (d.xmat[env._base, 0] - r[0, 0])/dt
        self.assertTrue(-.5 < rate < 0.)
        self.assertAlmostEqual(delta, -.35*(.8-r[0, 0])/.3*(-rate/.5), places=6)

    def test_opt_in_and_native_termination(self):
        cfg = dict(terrain="toys", command_mode="waypoint", toy_corridor=True, seed=32)
        self.assertFalse(T1Env(**cfg).route_guard)
        for override in (dict(terrain="bridge"), dict(command_mode="velocity"), dict(toy_corridor=False)):
            self.assertFalse(T1Env(**dict(cfg, **override), route_guard=True).route_guard)
        baseline, guarded = T1Env(**cfg), T1Env(**cfg, route_guard=True)
        def rollout(env):
            env.reset()
            env.data.qpos[1] = .423
            env.data.qvel[1] = .15
            return env.step(np.zeros(12))
        old, new = rollout(baseline), rollout(guarded)
        self.assertTrue(new[4]["exit_lateral"])
        self.assertTrue(new[2])
        self.assertLess(new[1], old[1])
        self.assertEqual(old[2:4], new[2:4])
        for i in (0, 4):
            self.assertEqual(old[i].keys(), new[i].keys())
            for k in old[i]:
                np.testing.assert_array_equal(old[i][k], new[i][k], err_msg=k)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "Optional JAX backend")
    def test_jax_parity(self):
        import jax
        import jax.numpy as jnp
        rows = [scenario(), scenario(.18, -.1), scenario(-.35, -.12, .9, .35, 2),
                scenario(.35, .10, -.9, .35, 1), scenario(-.41, -.5, -.95, -1.)]
        data = tuple(np.stack(vals).astype(np.int32 if i in (1, 2) else np.float32)
                     for i, vals in enumerate(zip(*rows)))
        def compute(xp, *args):
            return waypoint.tracking(xp, *args, challenge=True, toy_corridor=True, route_guard=True)
        actual = jax.jit(lambda *args: compute(jnp, *args))(*data)
        np.testing.assert_allclose(np.stack(actual), np.stack(compute(np, *data)), atol=1.e-5)
