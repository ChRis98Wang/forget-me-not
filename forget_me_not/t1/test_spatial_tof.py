"""Single-exposure diagnostics for T1's deployable front relief."""
from importlib.util import find_spec
import unittest

import numpy as np
import torch

from . import depth, spatial_tof


def _scene(pitch, roll, height=.356, box=None):
    """Independent ray-plane intersections. No map or pose reaches the estimator."""
    rays, lengths = depth._rays(0., "tof_v25")
    xyz = (rays*lengths[:, None]) @ depth.rotation(np, roll, pitch, 0.).T
    dz = np.maximum(-xyz[:, 2], 1.e-6)
    z = height/dz
    if box:
        x, y, h = box
        t = (height-h)/dz
        hit = (np.abs(.286+xyz[:, 0]*t-x) < .045) & (np.abs(xyz[:, 1]*t-y) < .045)
        z = np.where(hit, t, z)
    return torch.tensor(np.where((z >= .25) & (z < 6.), z, 6.).reshape(42, 72), dtype=torch.float32)


def synthetic_l4(count=256):
    from .precision_probe import l4_frames
    images, heights = l4_frames(count)
    labels = heights[:, 54:] > .0125
    pred = spatial_tof.relief_grid(images) > .020
    tp = (pred & labels).sum()
    return dict(precision=float(tp/pred.sum().clamp_min(1)), recall=float(tp/labels.sum().clamp_min(1)),
                prevalence=float(labels.float().mean()), frames=count)


class FrontRelief(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_floor_and_degenerate_exposures(self):
        flat = torch.stack([_scene(pitch, roll, h) for pitch in (-2., 7.5, 16.)
                            for roll in (-6., 4.) for h in (.32, .39)])
        self.assertFalse(spatial_tof.relief_grid(flat).any())
        frames = torch.full((8, 42, 72), 6.)
        for row, value in enumerate((float("nan"), float("inf"), -1., 0., .1, .8)):
            frames[row].fill_(value)
        frames[6, 26] = flat[0, 26]
        frames[7, -4:, -4:] = flat[0, -4:, -4:]
        self.assertFalse(spatial_tof.relief_grid(frames).any())
        with self.assertRaises(ValueError):
            spatial_tof.relief_grid(torch.empty(2, 190, 288))

    def test_height_direction_mount_and_clamp(self):
        image = torch.stack([_scene(7.5, 0., box=(.85, y, .05)) for y in (.12, -.12)])
        out = spatial_tof.relief_grid(image)
        self.assertEqual(out.argmax(-1).tolist(), [9+5, 9+3])
        torch.testing.assert_close(out.amax(-1), torch.full((2,), .05), atol=.001, rtol=0.)
        shifted = spatial_tof.relief_grid(image, mount_xy=(.586, .12))
        self.assertEqual(shifted.argmax(-1).tolist(), [18+6, 18+4])
        high = spatial_tof.relief_grid(_scene(7.5, 0., box=(.85, .12, .15)))
        self.assertAlmostEqual(float(high.max()), .08, places=5)

    def test_chunks_flattening_autocast_and_no_cross_lane_leakage(self):
        base = _scene(10., 3., box=(.85, -.24, .06))
        images = base.expand(3, 87, 42, 72).clone()
        images[1, 0].fill_(float("nan"))
        images.requires_grad_()
        out = spatial_tof.relief_grid(images)
        self.assertEqual(out.shape, (3, 87, 27))
        self.assertFalse(out.requires_grad)
        self.assertFalse(out[1, 0].any())
        self.assertGreater(out[2, -1].max(), .05)
        torch.testing.assert_close(out[2, -1], spatial_tof.relief_grid(base), atol=1.e-6, rtol=0.)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            duplicate = spatial_tof.relief_grid(images.flatten(-2))
        torch.testing.assert_close(out, duplicate, atol=0., rtol=0.)
        self.assertEqual(spatial_tof.relief_grid(images[:0]).shape, (0, 87, 27))

    @unittest.skipUnless(find_spec("warp"), "Optional Warp V25 renderer is unavailable")
    def test_matched_pose_enhanced_l4(self):
        result = synthetic_l4(64)
        self.assertGreater(result["prevalence"], .25)
        self.assertGreater(result["precision"], .85)
        self.assertGreater(result["recall"], .55)
