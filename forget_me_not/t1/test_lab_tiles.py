"""Full-grid Warp filter parity, including invalid pixels and partial resets."""
import importlib.util
import unittest

import numpy as np
import torch

from . import lab_tof, tof_reduce


@unittest.skipUnless(importlib.util.find_spec("warp"), "optional Warp runtime missing")
class TileTests(unittest.TestCase):
    def compare(self, device):
        from . import lab_tiles
        rng = np.random.default_rng(44)
        z = rng.uniform(.1, 6.1, (11, 190, 288)).astype(np.float32)
        z[0] = 2.45
        z[1] = 1. / np.linspace(.18, 1., 190)[:, None]
        z[2, ::2] = np.nan
        z[3, ::3] = np.inf
        z[4, ::2, ::2] = .249
        z[5] = 1.5
        z[5, ::4, 1:3] = .4
        z[6].fill(6.)
        z[7:] = rng.uniform(1.8, 1.87, z[7:].shape)
        actual = lab_tiles.reduce(torch.tensor(z, device=device))
        expected = tof_reduce.reduce_depth(np, z)
        np.testing.assert_allclose(actual.cpu().numpy(), expected, rtol=2.e-6, atol=2.e-6)
        self.assertEqual(tuple(lab_tiles.reduce(actual.new_empty((0, 190, 288))).shape), (0, 42, 72))

    def test_cpu(self):
        self.compare("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Warp interop")
    def test_cuda(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            self.compare("cuda")

    def test_exposure_matches_with_reset(self):
        engines = [lab_tof.ActiveToF(6, 311, "cpu", False, fused=flag) for flag in (True, False)]
        z = torch.rand(5, 190, 288, generator=torch.Generator().manual_seed(77)) * .24 + 1.1
        for mask in (np.ones(6, bool), np.arange(6) == 2):
            images = []
            for camera in engines:
                camera.reset(mask, 30000)
                images.append(camera.capture(z, torch.tensor([5, 1, 4, 2, 3])))
            torch.testing.assert_close(*images, rtol=2.e-6, atol=2.e-6)
            torch.testing.assert_close(engines[0].steps, engines[1].steps)
