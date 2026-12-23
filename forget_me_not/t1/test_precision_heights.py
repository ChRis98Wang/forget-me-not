"""Cross-check the periodic Warp labels against the unculled Torch reference."""
import math
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from . import lab_task, precision_heights, precision_terrain as terrain, precision_walk as walk, toy_map


@unittest.skipIf(precision_heights.wp is None, "optional Warp runtime missing")
class PrecisionHeights(unittest.TestCase):
    def compare(self, xyz, yaw, field):
        expected = toy_map.toy_heights(lab_task._TorchOps(xyz.device), xyz, yaw, field.nearby(xyz[:, :2]))
        actual = precision_heights.heights(xyz, yaw, field.maps)
        torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
        return actual

    def poses(self, device):
        n = 64
        field = terrain.Field(n, device, seed=15)
        field.reset(torch.arange(n, device=device), 9)
        gen = torch.Generator().manual_seed(42)
        # Non-contiguous view matches qpos[:, :3] in lab_task.
        pose = torch.randn((n, 21), generator=gen)
        pose[:, :2] *= 17.
        tiles = torch.arange(-4, 4).repeat_interleave(4)
        pose[:32, 0] = tiles*terrain.PERIOD
        pose[:32, 1] = -tiles*terrain.PERIOD
        pose[:32, :2] += torch.tensor([-.00001, 0., .00001, .065]).repeat(8, 1).reshape(-1, 1)
        pose[:32, 3] = torch.arange(32)*math.pi/4
        pose = pose.to(device)
        actual = self.compare(pose[:, :3], pose[:, 3], field)
        self.assertGreater((actual > 0.).sum().item(), n)
        field.reset(torch.arange(n, device=device), 4)
        self.compare(pose[:, :3], pose[:, 3], field)

    def test_rotations_and_both_periodic_seams(self):
        self.poses("cpu")

    def footprints(self, device):
        task = SimpleNamespace()
        walk.init(task, device, seed=9)
        n = 143  # Exceed the reference implementation's 128-world chunk size.
        field = terrain.Field(n, device, seed=13)
        ids = torch.arange(n, device=device)
        lanes = np.arange(n)
        state = dict(layout=torch.empty(n, terrain.SLOTS, 5, device=device),
                     toy_object=torch.empty(n, terrain.SLOTS, device=device, dtype=torch.int32))
        pose = torch.randn(n, 4, generator=torch.Generator().manual_seed(14))
        pose[:, :2] *= 11.
        pose[:64, 0] = torch.arange(-32, 32)*terrain.CELL
        pose[:64, 1] = torch.arange(-32, 32)*terrain.PERIOD
        pose[:64, 3] = torch.arange(64)*math.pi/4
        centers = pose[:, :2].numpy().copy()
        # Simulate a one-tick delay in relocating the collision window.
        pose[:64, :2] += torch.tensor([[-.02, .02], [.01, -.01], [.0, .0], [-.00001, .00001]]).repeat(16, 1)
        pose = pose.to(device)
        args = task, pose[:, :3], pose[:, 3], state["layout"]
        for level in (4, 9):
            field.reset(ids, level)
            # Spatial culling assumes even the outer faces of compound pieces
            # remain inside the parent cell, not just their centres.
            axis = torch.arange(terrain.CELLS, device=device)
            lo = torch.cartesian_prod(axis, axis)[None, :, None] * terrain.CELL
            center, half = field.maps[..., :2], field.maps[..., 2:4]
            inside = ((center-half >= lo) & (center+half <= lo + terrain.CELL)).all(-1)
            self.assertTrue((inside | (field.maps[..., 4] <= 0)).all())
            field.refresh(state, lanes, centers, ids, reset=True)
            expected = walk.labels(*args, ids)
            actual = precision_heights.foot_clearance(*args, ids)
            torch.testing.assert_close(actual, expected, atol=0., rtol=0.)
            self.assertTrue((actual < 0.).any())
            self.assertTrue((actual > 0.).any())
            partial = precision_heights.foot_clearance(*args, ids[::2])
            merged = precision_heights.foot_clearance(*args, ids[1::2], partial)
            torch.testing.assert_close(merged, expected, atol=0., rtol=0.)
            self.assertFalse(partial[1::2].any())
            self.assertFalse(precision_heights.foot_clearance(*args, ids[:0]).any())

    def test_rotated_footprints_and_partial_reset(self):
        self.footprints("cpu")

    def test_strict_edges_tallest_and_empty(self):
        field = terrain.Field(1, "cpu", 9)
        field.maps.zero_()
        # hx + x = .08 exactly, so the cell ending there has a target
        # but the adjacent cell starting at .08 must stay empty.
        field.maps[0, 0, :3] = torch.tensor([[.04, .04, .04, .01, .025],
                                             [.04, .04, .04, .01, .050],
                                             [.10, .04, .04, .01, -1.]])
        actual = self.compare(torch.zeros(1, 3), torch.zeros(1), field).view(9, 9)
        self.assertAlmostEqual(actual[3, 4].item(), .05)
        self.assertEqual(actual[4, 4].item(), 0.)
        self.assertEqual(precision_heights.heights(torch.empty(0, 3), torch.empty(0),
                                                   field.maps[:0]).shape, (0, 81))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_current_stream(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            self.poses("cuda")
            self.footprints("cuda")
