"""Deterministic ToF randomization, independent from the physics engine."""
import importlib.util
import json
import unittest

import numpy as np

from . import depth, vision_dr


def sample(preset="deploy", n=4, seed=42):
    return vision_dr.Episodes(n, seed, preset).reset(np.ones(n, bool))


class VisionRandomization(unittest.TestCase):
    def test_presets_and_partial_reset(self):
        for name in vision_dr.PRESETS:
            json.dumps(vision_dr.describe(name), allow_nan=False)
        with self.assertRaises(ValueError):
            vision_dr.Episodes(1, 0, "unknown")
        batch = vision_dr.Episodes(3, 100, "strong")
        lane = vision_dr.Episodes(1, 101, "strong")
        start = {k: v.copy() for k, v in batch.reset([1, 1, 1]).items()}
        single = lane.reset([1])
        for key, val in start.items():
            np.testing.assert_array_equal(val[1], single[key][0])
        new = batch.reset([0, 1, 0])
        second = lane.reset([1])
        for key, val in new.items():
            np.testing.assert_array_equal(val[1], second[key][0])
            np.testing.assert_array_equal(val[[0, 2]], start[key][[0, 2]])
        self.assertNotEqual(start["key"][1], new["key"][1])
        self.assertEqual(new["mount"].shape, (3, 3))
        self.assertEqual(new["key"].dtype, np.uint32)
        self.assertTrue(np.all(np.abs(new["mount"]) <= .01))
        self.assertTrue(np.all(np.abs(new["pitch"]) <= 3.))

    def test_latency_ticks(self):
        for name, limit in (("off", 0), ("deploy", 2), ("strong", vision_dr.MAX_LATENCY)):
            lag = sample(name, 100)["latency"]
            self.assertEqual(lag.shape, (100,))
            self.assertEqual(lag.dtype, np.int32)
            self.assertEqual(set(lag), set(range(limit + 1)))

    def test_repeat_is_lane_local_and_never_uses_previous_episode(self):
        p = sample("off", 3)
        p["freeze"][:] = [1., 1., 0.]
        clean = np.full((3, 42, 72), 2., np.float32)
        previous = np.full_like(clean, 1.)
        out = vision_dr.corrupt(np, p, np.array([0, 5, 5]), clean, previous)
        np.testing.assert_array_equal(out[:, 0, 0], [2., 1., 2.])
        p["freeze"].fill(0.)
        clean[0, 0, :7] = [np.nan, np.inf, -1., 0., .01, 10., .9]
        out = vision_dr.corrupt(np, p, np.zeros(3), clean, None)
        np.testing.assert_array_equal(out[0, 0, :6], [depth.FAR]*4 + [depth.NEAR, depth.FAR])
        np.testing.assert_array_equal(out[:, 1:], clean[:, 1:])
        self.assertEqual(out.dtype, np.float32)

    def test_depth_dependent_noise_and_range(self):
        p = sample("off", 1)
        p["sigma"].fill(.005)
        z = np.ones((1, 42, 72), np.float32)
        steps = np.array([5], np.int32)
        near = vision_dr.corrupt(np, p, steps, z, None)
        np.testing.assert_array_equal(near, vision_dr.corrupt(np, p, steps, z, None))
        self.assertFalse(np.array_equal(near, vision_dr.corrupt(np, p, steps+5, z, None)))
        far = vision_dr.corrupt(np, p, steps, 4*z, None)
        self.assertAlmostEqual(float(np.std(near)), .005, delta=.0004)
        self.assertAlmostEqual(float(np.std(far) / np.std(near)), 4.75, delta=.001)
        z[:, :, :8] = depth.FAR
        result = vision_dr.corrupt(np, sample("strong", 1), steps, z, None)
        self.assertTrue(np.all((depth.NEAR <= result) & (result <= depth.FAR)))
        self.assertTrue(np.all(result[:, :, :8] == depth.FAR))

    def test_edge_fault_is_local_and_patch_is_contiguous(self):
        p = sample("off", 1)
        steps = np.array([0], np.int32)
        z = np.ones((1, 42, 72), np.float32)
        z[:, :, 36:] = 2.
        p["edge"].fill(1.)
        result = vision_dr.corrupt(np, p, steps, z, None)
        np.testing.assert_array_equal(result[:, :, :35], z[:, :, :35])
        self.assertTrue(np.all((result[:, :, 35] > 1.) & (result[:, :, 35] < 2.)))
        np.testing.assert_array_equal(result[:, :, 36:], z[:, :, 36:])
        p["patch"].fill(1.)
        p["patch_width"].fill(5)
        p["patch_height"].fill(4)
        patch = vision_dr.corrupt(np, p, steps, z, None)[0] == depth.FAR
        rows, cols = np.nonzero(patch)
        self.assertEqual((patch.sum(), np.ptp(rows), np.ptp(cols)), (20, 3, 4))

    @unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
    def test_numpy_and_jit_match_to_depth_quantization(self):
        import jax
        import jax.numpy as jnp
        apply = jax.jit(lambda p, steps, z, old: vision_dr.corrupt(jnp, p, steps, z, old))
        rng = np.random.default_rng(2)
        z = rng.uniform(.5, 3., size=(4, 42, 72)).astype(np.float32)
        z[..., :3] = depth.FAR
        old = np.ones_like(z)
        steps = np.array([0, 5, 35, 2205], np.int32)
        for name in vision_dr.PRESETS:
            params = sample(name)
            expected = vision_dr.corrupt(np, params, steps, z, old)
            actual = np.asarray(apply(params, steps, z, old))
            np.testing.assert_array_equal(expected == depth.FAR, actual == depth.FAR)
            # Fused float32 multiply-adds can round to the adjacent depth bin.
            tolerance = params["quantum"][:, None, None] + 1e-6
            self.assertTrue(np.all(np.abs(expected - actual) <= tolerance))
