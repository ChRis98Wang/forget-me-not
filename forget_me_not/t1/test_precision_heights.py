"""Cross-check the periodic Warp labels against the unculled Torch reference."""
import math
import unittest

import torch

from . import lab_task, precision_heights, precision_terrain as terrain, toy_map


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
