"""MuJoCo batch ordering, asynchronous reset and worker failure regressions."""
import multiprocessing as mp
import unittest

import numpy as np

from .env import T1Env
from .vector import VectorEnv


class VectorEnvTest(unittest.TestCase):
    def assert_batch_equal(self, a, b):
        self.assertEqual(a.keys(), b.keys())
        for key in a:
            np.testing.assert_array_equal(a[key], b[key], err_msg=key)

    def test_worker_count_independent_and_async_depth(self):
        cfg = dict(terrain="stones")
        actions = np.random.default_rng(22).normal(size=(8, 5, 12)) * .05
        with VectorEnv(5, cfg, 21) as local, VectorEnv(5, cfg, 21, workers=2) as pool:
            start = pool.reset()
            self.assert_batch_equal(local.reset(), start)
            original = start["depth"].copy()
            self.assertEqual(original.shape, (5, 42, 72))
            for i in range(5):
                ref = T1Env(**cfg, seed=21 + i).reset()
                np.testing.assert_array_equal(original[i], ref["depth"])
            self.assertIsNone(pool.reset_done([False] * 5))
            for tick, action in enumerate(actions):
                if tick == 2:
                    mask = [False, True, False, False, True]
                    new = dict(terrain="flat", speed=.35)
                    subset = pool.reset_done(mask, new)
                    self.assert_batch_equal(local.reset_done(mask, new), subset)
                    self.assertEqual(subset["depth"].shape, (2, 42, 72))
                    self.assertTrue(subset["fresh"].all())
                batch = pool.step(action)
                serial = local.step(action)
                self.assert_batch_equal(serial[0], batch[0])
                for expected, actual in zip(serial[1:4], batch[1:4]):
                    np.testing.assert_array_equal(expected, actual)
                for expected, actual in zip(serial[4], batch[4]):
                    self.assert_batch_equal(expected, actual)
                if tick == 4:
                    obs = batch[0]
                    np.testing.assert_allclose(obs["command"][:, 0], [.2, .35, .2, .2, .35])
                    np.testing.assert_array_equal(obs["fresh"], [1, 0, 1, 1, 0])
                    np.testing.assert_array_equal(obs["depth"][mask], subset["depth"])
            # Returning to stones must advance each original RNG stream.
            next_layout = pool.reset_done(mask, cfg)
            for row, index in enumerate((1, 4)):
                ref = T1Env(**cfg, seed=21 + index)
                ref.reset()
                np.testing.assert_array_equal(ref.reset()["depth"], next_layout["depth"][row])
            np.testing.assert_array_equal(original, start["depth"])

    def test_time_limit_does_not_auto_reset(self):
        with VectorEnv(2, {}, 7) as envs:
            self.assertEqual(len(envs), 2)
            envs.reset()
            envs[1].max_steps = 1
            obs, rewards, terms, timeouts, _ = envs.step(np.zeros((2, 12)))
            self.assertEqual(rewards.dtype, np.float32)
            self.assertEqual(terms.dtype, np.bool_)
            self.assertFalse(terms.any())
            np.testing.assert_array_equal(timeouts, [False, True])
            self.assertFalse(obs["fresh"].any())
            fresh = envs.reset_done(terms | timeouts)
            self.assertTrue(fresh["fresh"][0])
            self.assertFalse(obs["fresh"].any())
            self.assertEqual(envs[0].steps, 1)
            self.assertEqual(envs[1].steps, 0)

    def test_inplace_curriculum_change_applies_only_on_reset(self):
        cfg = dict(speed=.2, mount=np.array([.286, 0., -.014]))
        with VectorEnv(2, cfg, 7) as envs:
            envs.reset()
            cfg["speed"] = .3
            envs.reset_done([True, False], cfg)
            obs, *_ = envs.step(np.zeros((2, 12)))
            np.testing.assert_allclose(obs["command"][:, 0], [.3, .2])

    def test_remote_error_closes_all_workers(self):
        before = {p.pid for p in mp.active_children()}
        with VectorEnv(3, {}, 7, workers=2) as envs:
            envs.reset()
            with self.assertRaisesRegex(RuntimeError, "Expected flat or stones"):
                envs.reset_done([False, True, False], dict(terrain="invalid"))
            with self.assertRaisesRegex(RuntimeError, "closed"):
                envs.reset()
        self.assertFalse({p.pid for p in mp.active_children()} - before)

    def test_invalid_batch_rejected_before_physics(self):
        with VectorEnv(2, {}, 7) as envs:
            envs.reset()
            with self.assertRaises(ValueError):
                envs.step(np.zeros((1, 12)))
            with self.assertRaises(ValueError):
                envs.step(np.full((2, 12), np.nan))
            with self.assertRaises(ValueError):
                envs.reset_done([True])
            self.assertEqual(envs[0].steps, 0)
