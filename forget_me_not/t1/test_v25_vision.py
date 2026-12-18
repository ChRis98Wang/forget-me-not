"""V25 camera randomization at reset and on the sampled raw pixel grid."""
import importlib.util
import json
import unittest

import numpy as np

from . import depth, vision_dr


def sample(n=8, steps=30_000):
    return vision_dr.Episodes(n, 42, "v25").reset(np.ones(n, bool), control_steps=steps)


class V25VisionTests(unittest.TestCase):
    def test_metadata_and_ramp(self):
        desc = json.loads(json.dumps(vision_dr.describe("v25"), allow_nan=False))
        self.assertEqual((desc["raw_width"], desc["raw_height"]), (288, 190))
        self.assertEqual(desc["fixed_fov_deg"], [112., 82.])
        self.assertEqual(desc["optical_z_m"], [.25, 6.])
        self.assertEqual(vision_dr.max_latency("strong"), 4)
        self.assertEqual(vision_dr.max_latency("v25"), 6)
        with self.assertRaises(ValueError):
            vision_dr.v25_progress(-1)
        cold = sample(1024, 0)
        self.assertAlmostEqual(cold["heavy"].mean(), .70, delta=.05)
        for tick, progress in ((0, 0.), (15_000, .5), (30_000, 1.), (60_000, 1.)):
            p = sample(1024, tick)
            self.assertEqual(vision_dr.v25_progress(tick), progress)
            np.testing.assert_array_equal(p["heavy"], cold["heavy"])
            np.testing.assert_array_equal(p["strength"], progress * p["heavy"])
            for field, limit in (("mount", .003), ("roll", 2.), ("pitch", 3.), ("yaw", 2.)):
                np.testing.assert_array_equal(p[field], cold[field])
                self.assertTrue(np.all(np.abs(p[field]) <= limit))
                self.assertTrue(np.all(np.std(p[field], axis=0) > .5 * limit))
            for heavy in (False, True):
                select = p["heavy"] == heavy
                t = progress if heavy else 0.
                self.assertEqual(set(p["latency"][select]), set(range(2, 4 + int(3*t))))
                np.testing.assert_allclose(p["hole_fraction"][select], .02 + .02*t)
                for values, cap in ((abs(p["scale"]-1.), .01 + .01*t),
                                    (p["sigma"], .030 + .020*t),
                                    (p["pixel_drop"], .015 + .015*t)):
                    self.assertTrue(np.all(values[select] >= 0.))
                    self.assertLessEqual(values[select].max(), cap + 1.e-7)
                    self.assertGreater(values[select].max(), .95 * cap)

    def test_partial_resets_keep_other_calibrations_and_random_streams(self):
        batch = vision_dr.Episodes(3, 100, "v25")
        lane = vision_dr.Episodes(1, 101, "v25")
        first = {k: v.copy() for k, v in batch.reset([1, 1, 1]).items()}
        lane.reset([1])
        result = batch.reset([0, 1, 0], control_steps=30_000)
        reference = lane.reset([1], control_steps=30_000)
        self.assertNotEqual(result["key"][1], first["key"][1])
        for key, values in result.items():
            np.testing.assert_array_equal(values[[0, 2]], first[key][[0, 2]])
            np.testing.assert_array_equal(values[1], reference[key][0])

    def test_raw_corruption_equals_sparse_capture(self):
        p = sample()
        raw = np.random.default_rng(4).uniform(.3, 5., size=(8, 190, 288)).astype(np.float32)
        raw[:, :, :16] = depth.FAR
        ticks = np.arange(8) * 5
        projected = raw[:, depth.V25_ROWS[:, None], depth.V25_COLS]
        expected = vision_dr.corrupt(np, p, ticks, raw, None)
        actual = vision_dr.corrupt(np, p, ticks, projected, np.zeros_like(projected))
        np.testing.assert_allclose(actual, expected[:, depth.V25_ROWS[:, None], depth.V25_COLS],
                                   rtol=0., atol=1.e-6)
        self.assertTrue(np.all(actual[:, :, :4] == depth.FAR))

    def test_noise_distribution_loss_and_contiguous_rectangles(self):
        p = sample()
        p["scale"].fill(1.)
        p["hole_fraction"].fill(0.)
        p["pixel_drop"].fill(0.)
        p["sigma"].fill(.05)
        ticks = np.zeros(8, np.int32)
        unit = np.ones((8, 190, 288), np.float32)
        for z in (1., 5.):
            measured = vision_dr.corrupt(np, p, ticks, unit*z, None)
            noise = (measured - z) / (.05 * z / 6.)
            self.assertAlmostEqual(float(noise.mean()), 0., delta=.01)
            self.assertAlmostEqual(float(noise.std()), 1., delta=.01)
            self.assertAlmostEqual(float((noise**4).mean()), 3., delta=.08)
        p["sigma"].fill(0.)
        p["pixel_drop"].fill(.03)
        dropped = vision_dr.corrupt(np, p, ticks, unit, None) == depth.FAR
        self.assertAlmostEqual(float(dropped.mean()), .03, delta=.001)
        p["pixel_drop"].fill(0.)
        p["hole_fraction"].fill(.04)
        holes = vision_dr.corrupt(np, p, ticks, unit, None) == depth.FAR
        for hole in holes:
            rows, cols = np.nonzero(hole)
            width, height = np.ptp(cols) + 1, np.ptp(rows) + 1
            self.assertEqual(width * height, hole.sum())
            self.assertLessEqual((width-.5) * (height-.5), .04 * hole.size)
        next_holes = vision_dr.corrupt(np, p, ticks+5, unit, None) == depth.FAR
        self.assertFalse(np.array_equal(holes, next_holes))

    @unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
    def test_full_ramp_jit(self):
        import jax
        import jax.numpy as jnp
        apply = jax.jit(lambda p, steps, z: vision_dr.corrupt(jnp, p, steps, z, None))
        p = sample()
        ticks = np.arange(8, dtype=np.int32) * 55
        z = np.full((8, 42, 72), 5., np.float32)
        expected = vision_dr.corrupt(np, p, ticks, z, None)
        actual = np.asarray(apply(p, ticks, z))
        np.testing.assert_array_equal(expected == depth.FAR, actual == depth.FAR)
        np.testing.assert_allclose(expected, actual, rtol=0., atol=1.e-6)
