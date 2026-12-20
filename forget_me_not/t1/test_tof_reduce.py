"""Raw-depth regression tests. No physics or sensor hardware required."""
import importlib.util
import unittest

import numpy as np

from . import tof_reduce


def _plane(h, w):
    y = (np.arange(h, dtype=np.float32) + .5) / h
    x = (np.arange(w, dtype=np.float32) + .5) / w
    return 1. / (.26 + 1.6*y[:, None] + .085*x)


def _fixtures():
    rng = np.random.default_rng(295)
    raw = rng.uniform(-.5, 7., (4, 190, 288)).astype(np.float32)
    raw[0] = _plane(190, 288)
    raw[1] = rng.normal(1., .012, (190, 288))
    raw[2, :, :8] = [np.nan, np.inf, -np.inf, 0., 6., .001, .25, .25]
    return raw


class ReduceDepthTests(unittest.TestCase):
    def test_pixel_centres_on_tilted_plane(self):
        actual = tof_reduce.reduce_depth(np, _plane(190, 288))
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, _plane(42, 72), atol=3.e-6, rtol=1.e-6)

    def test_invalid_spikes_foreground_and_masked_row(self):
        raw = np.full((190, 288), 2., np.float32)
        raw[:5, :4] = np.nan
        raw[2, 6] = .3             # unsupported centre spike
        raw[:2, 8] = .5            # supported foreground outside the centre
        raw[4, 15] = raw[4, 16] = .5  # singletons in different tiles
        raw[9, 20:22] = .8        # row 9 only belongs to the third tile
        raw[-2:, -1] = .75
        actual = tof_reduce.reduce_depth(np, raw)
        np.testing.assert_allclose(actual[0, :5], [6., 2., .5, 2., 2.])
        np.testing.assert_allclose(actual[1:3, 5], [2., .8])
        self.assertAlmostEqual(float(actual[-1, -1]), .75, places=5)

    def test_shape_and_sensor_range(self):
        values = np.array([.24, .25, 6., 7., -1., 0., np.inf, np.nan])
        raw = np.broadcast_to(values.reshape(2, 4, 1, 1), (2, 4, 190, 288))
        expected = np.full((2, 4, 42, 72), 6., np.float32)
        expected[0, 1] = .25
        np.testing.assert_array_equal(tof_reduce.reduce_depth(np, raw), expected)
        self.assertEqual(tof_reduce.reduce_depth(np, raw[:0]).shape, (0, 4, 42, 72))
        for shape in ((288, 190), (42, 72), (190,)):
            with self.assertRaises(ValueError):
                tof_reduce.reduce_depth(np, np.zeros(shape))

    def test_lower_median_and_support(self):
        a = np.array([[[4., 1.], [2., 3.]], [[4., 1.], [2., 3.]]], np.float32)
        ok = np.ones_like(a, dtype=bool)
        ok[1, 1, 1] = False
        result = tof_reduce._slope(np, a, np.zeros_like(a), ok)
        np.testing.assert_array_equal(result.ravel(), [2., 0.])

    @unittest.skipUnless(importlib.util.find_spec("jax"), "Optional JAX runtime")
    def test_jax_jit_matches_numpy(self):
        import jax
        import jax.numpy as jnp

        raw = _fixtures()
        actual = jax.jit(lambda z: tof_reduce.reduce_depth(jnp, z))(raw)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, tof_reduce.reduce_depth(np, raw), atol=3.e-6, rtol=1.e-6)

    @unittest.skipUnless(importlib.util.find_spec(".lab_tof", __package__), "Isaac Lab branch only")
    def test_torch_matches_numpy(self):
        import torch
        from . import lab_tof

        raw = _fixtures()
        actual = lab_tof.reduce_depth(torch.from_numpy(raw))
        np.testing.assert_allclose(actual.numpy(), tof_reduce.reduce_depth(np, raw), atol=3.e-6, rtol=1.e-6)
