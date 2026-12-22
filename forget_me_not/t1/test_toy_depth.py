"""The V25 obstacle extractor consumes only a reduced optical-depth frame."""
import unittest

import mujoco
import numpy as np
import torch

from . import depth
from .env import _scene
from .toy_depth import ToyDepth


def render(boxes, z=.37, roll=0., pitch=0., mount=None, tilt=None):
    model = _scene(boxes, "toys")
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    pose = (np.array([0., 0., z]), depth.rotation(np, roll, pitch, 0.))
    return torch.from_numpy(depth.render(model, data, camera="tof_v25", pose=pose,
                                         mount=mount, pitch_deg=tilt))


class ToyDepthTests(unittest.TestCase):
    def test_device_and_invalid_inputs(self):
        detector = ToyDepth()
        self.assertFalse(list(detector.parameters()))
        self.assertFalse(detector.state_dict())
        with self.assertRaises(ValueError):
            detector(torch.ones(2, 190, 288))
        self.assertEqual(detector(torch.empty(0, 42, 72)).shape, (0, 8, 3))
        invalid = torch.tensor([0., 6., .20, float("nan"), float("inf"), .8])
        images = invalid[:, None, None].expand(-1, 42, 72).clone()
        images[0, 41, :] = .65  # Singular row.
        images[1, 35:38, 33:38] = .52  # Too few returns to fit the ground.
        self.assertTrue(torch.equal(detector(images), torch.zeros(6, 8, 3)))

    def test_flat_floor_holes_and_isolated_returns(self):
        floor = render([], z=.4, pitch=6., roll=-3.)
        altered = floor.clone()
        altered[22:35, 15:31] = 6.
        altered[35, 50] *= .88
        altered[39, 11] = float("nan")
        self.assertFalse(ToyDepth()(torch.stack([floor, altered])).any())

    def test_positions_in_level_heading_frame_and_mount_override(self):
        boxes = [[.75, .16, .035, .029, .048], [1.05, -.14, .035, .029, .048]]
        for mount, tilt in [(None, None), ([.26, .05, 0.], 11.)]:
            detector = ToyDepth(mount, tilt)
            images = torch.stack([render(boxes, z, roll, pitch, mount, tilt) for z, roll, pitch in
                                  ((.40, 0., 0.), (.36, 7., -6.), (.38, -6., 9.))])
            batch = detector(images)
            self.assertEqual(batch.shape, (3, 8, 3))
            self.assertFalse(batch[:, 2:].any())
            self.assertTrue(((batch[:, :2, 2] > 0.) & (batch[:, :2, 2] <= 1.)).all())
            for image, points in zip(images, batch):
                expected = torch.tensor(boxes)[:, :2]
                actual = points[:2, :2]
                torch.testing.assert_close(actual[actual[:, 0].argsort()], expected, atol=.025, rtol=0.)
                torch.testing.assert_close(detector(image[None])[0], points, atol=.003, rtol=0.)

    def test_repeated_frames_do_not_keep_previous_toys(self):
        sensor = ToyDepth()
        image = render([[.65, .09, .047, .039, .067]])
        found = sensor(image[None])
        self.assertGreater(found[0, 0, 2].item(), 0.)
        self.assertFalse(found[0, 1:].any())
        self.assertFalse(sensor(render([])[None]).any())
        torch.testing.assert_close(sensor(image[None]), found)
