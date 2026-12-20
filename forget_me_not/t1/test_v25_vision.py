"""V25 camera randomization at reset and before full-grid reduction."""
import importlib.util
import json
import unittest

import numpy as np

from . import depth, tof_reduce, vision_dr


def sample(n=8, steps=30_000):
    return vision_dr.Episodes(n, 42, "v25").reset(np.ones(n, bool), control_steps=steps)


class V25VisionTests(unittest.TestCase):
    def test_metadata_and_ramp(self):
        desc = json.loads(json.dumps(vision_dr.describe("v25"), allow_nan=False))
        self.assertEqual((desc["raw_width"], desc["raw_height"]), (288, 190))
        self.assertTrue(desc["full_grid"])
        self.assertEqual(desc["policy_shape"], [42, 72])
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

    def test_raw_corruption_precedes_reduction(self):
        p = sample(2)
        raw = np.full((2, 190, 288), 2., np.float32)
        raw[:, :, :16] = depth.FAR
        expected = vision_dr._v25_corrupt(np, p, vision_dr._mix(np, p["key"]), raw)
        ticks = np.zeros(2, np.int32)
        actual = vision_dr.corrupt(np, p, ticks, raw, np.zeros((2, 42, 72), np.float32))
        self.assertEqual(actual.shape, (2, 42, 72))
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_array_equal(actual, tof_reduce.reduce_depth(np, expected))
        self.assertTrue(np.all(actual[:, :, :4] == depth.FAR))

    def test_foreground_away_from_centre_invalid_codes_and_reduced_input(self):
        p = sample(1)
        for key in ("sigma", "pixel_drop", "hole_fraction"):
            p[key].fill(0.)
        p["scale"].fill(1.)
        raw = np.full((1, 190, 288), 2., np.float32)
        raw[:, :2, 0] = .8
        raw[:, 2, 6] = .3
        raw[:, :, 8:16] = [np.nan, np.inf, -1., 0., .249, .1, 6., 100.]
        ticks = np.zeros(1, np.int32)
        reduced = vision_dr.corrupt(np, p, ticks, raw, None)
        np.testing.assert_allclose(reduced[0, 0, :4], [.8, 2., 6., 6.], atol=1.e-6)
        np.testing.assert_array_equal(vision_dr.corrupt(np, p, ticks, reduced, None), reduced)
        with self.assertRaises(ValueError):
            vision_dr.corrupt(np, p, ticks, raw[:, :-1], None)

    def test_noise_distribution_loss_and_contiguous_rectangles(self):
        p = sample()
        p["scale"].fill(1.)
        p["hole_fraction"].fill(0.)
        p["pixel_drop"].fill(0.)
        p["sigma"].fill(.05)
        # Inspect sensor statistics before pooling neighbouring pixels.
        frame = vision_dr._mix(np, p["key"])
        unit = np.ones((8, 190, 288), np.float32)
        for z in (1., 5.):
            measured = vision_dr._v25_corrupt(np, p, frame, unit*z)
            noise = (measured - z) / (.05 * z / 6.)
            self.assertAlmostEqual(float(noise.mean()), 0., delta=.01)
            self.assertAlmostEqual(float(noise.std()), 1., delta=.01)
            self.assertAlmostEqual(float((noise**4).mean()), 3., delta=.08)
        p["sigma"].fill(0.)
        p["pixel_drop"].fill(.03)
        dropped = vision_dr._v25_corrupt(np, p, frame, unit) == depth.FAR
        self.assertAlmostEqual(float(dropped.mean()), .03, delta=.001)
        p["pixel_drop"].fill(0.)
        p["hole_fraction"].fill(.04)
        holes = vision_dr._v25_corrupt(np, p, frame, unit) == depth.FAR
        for hole in holes:
            rows, cols = np.nonzero(hole)
            width, height = np.ptp(cols) + 1, np.ptp(rows) + 1
            self.assertEqual(width * height, hole.sum())
            self.assertLessEqual((width-.5) * (height-.5), .04 * hole.size)
        next_holes = vision_dr._v25_corrupt(np, p, vision_dr._mix(np, frame), unit) == depth.FAR
        self.assertFalse(np.array_equal(holes, next_holes))

    @unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
    def test_full_ramp_jit(self):
        import jax
        import jax.numpy as jnp
        apply = jax.jit(lambda p, steps, z: vision_dr.corrupt(jnp, p, steps, z, None))
        p = sample()
        ticks = np.arange(8, dtype=np.int32) * 55
        z = np.full((8, 190, 288), 5., np.float32)
        z[:, :5, :8] = .1
        z[:, 25:, 20:] = 1.5
        expected = vision_dr.corrupt(np, p, ticks, z, None)
        actual = np.asarray(apply(p, ticks, z))
        np.testing.assert_array_equal(expected == depth.FAR, actual == depth.FAR)
        np.testing.assert_allclose(expected, actual, rtol=0., atol=5.e-6)
