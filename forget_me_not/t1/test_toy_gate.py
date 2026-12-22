"""Check per-segment toy credit without changing episode-level success."""
import importlib.util
import unittest

import numpy as np
import torch

from . import challenges
from .env import T1Env


class ToyGateTests(unittest.TestCase):
    def test_native_paid_gates_wait_release_and_strict_home(self):
        for corridor in (True, False):
            env = T1Env(terrain="toys", command_mode="waypoint", toy_corridor=corridor, wait_s=.02)
            env.reset()

            def tick(at_gate=True, hit=False):
                # Keep real route transitions, but force known contacts and positions.
                def physics(_):
                    if at_gate:
                        env.data.qpos[:2] = env.path[env.wp_index]
                    env.tick_events, env.tick_peak = int(hit), 2.*hit
                    env.toy_count += env.tick_events
                    return np.ones(4, bool), False
                env._physics = physics
                return env.step(np.zeros(12))[-1]

            self.assertEqual(tick(at_gate=False, hit=True)["toy_clean_gate"], 0.)
            self.assertEqual(tick()["toy_clean_gate"], 0.)  # earlier hit on this segment
            self.assertEqual(tick()["toy_clean_gate"], 3.*corridor)
            self.assertEqual(tick(hit=True)["toy_clean_gate"], 0.)  # gate tick counts
            self.assertEqual(tick()["toy_clean_gate"], 3.*corridor)
            self.assertEqual(tick()["toy_clean_gate"], 6.*corridor)  # turn
            self.assertEqual(tick()["toy_clean_gate"], 4.5*corridor)  # release
            for _ in range(4):
                self.assertEqual(tick()["toy_clean_gate"], 3.*corridor)
            home = tick()
            self.assertTrue(home["arrived"])
            self.assertFalse(home["success"])
            self.assertEqual(home["toy_clean_gate"], 0.)
            self.assertEqual(env.toy_count, 2)
            env.reset()
            tick(at_gate=False, hit=True)
            env.reset()
            self.assertEqual(tick()["toy_clean_gate"], 3.)

    def test_corridor_finish_uses_whole_episode(self):
        for total in (0, 1):
            adjustment, terms = challenges.toy_reward(
                np, np.zeros((4, 3)), np.array([[2., 0., .03, .03, .05]]),
                0, 0., False, np.array([1., 0.]), 2, total, True, 0.,
                toy_corridor=True, segment_hit=False)
            self.assertEqual(terms["toy_clean_gate"], 0.)
            self.assertEqual(adjustment, 0. if total else 64.)

    def check_lanes(self, step, array):
        # Last two lanes model sustained contact during cooldown and a timeout.
        args = ([True, False, False, False, True], [0, 1, 0, 0, 0],
                [0., 2., .5, .51, 0.], [0., 4., 6., 8., -8.])
        hit, carry = step(*map(array, args))
        np.testing.assert_array_equal(hit, [True, True, False, True, True])
        np.testing.assert_array_equal(carry, [True, False, False, False, True])

    def test_torch_lanes(self):
        self.check_lanes(challenges.toy_segment, torch.as_tensor)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "Optional JAX environment")
    def test_mjx_lanes(self):
        import jax
        import jax.numpy as jnp
        self.check_lanes(jax.jit(challenges.toy_segment), jnp.asarray)
