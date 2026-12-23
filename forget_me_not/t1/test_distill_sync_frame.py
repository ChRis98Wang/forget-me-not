"""Deployment checks for incoming V25 exposures, independent of the renderer."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import depth, gait
from .distill_policy import JointController, JointStudent


class SyncFrameTest(unittest.TestCase):
    def setUp(self):
        self.ctrl = JointController(JointStudent(sync_read=True), frequency=3.2)
        self.inputs = dict(omega=[0.] * 3, gravity=[0., 0., -1.], q=gait.HOME,
                           qd=np.zeros(12), command=[1., 0., 0., 1., 17.])

    def test_bad_fresh_frame_cannot_advance_control_or_memory(self):
        c = self.ctrl
        c.step(time_s=0., **self.inputs, depth_m=np.ones(depth.POLICY_SHAPE), depth_time_s=0.)
        snapshot = [x.clone() for x in (c.phase, c.previous_q_command, c.memory, c._depth)]
        with patch.object(c.policy, "act", side_effect=AssertionError("bad frame reached actor")):
            for shape in (depth.RAW_SHAPE, depth.POLICY_SHAPE):
                for invalid in (np.inf, np.nan, 0., .10, depth.FAR, 1500.):
                    with self.subTest(shape=shape, value=invalid), self.assertRaisesRegex(ValueError, "metres"):
                        c.step(time_s=.02, **self.inputs, depth_m=np.full(shape, invalid), depth_time_s=.02)
            for shape in ((288, 190), (42, 71), (190, 288, 1), (84, 144)):
                with self.subTest(shape=shape), self.assertRaises(ValueError):
                    c.step(time_s=.02, **self.inputs, depth_m=np.ones(shape), depth_time_s=.02)
        self.assertEqual((c.time_s, c.depth_time_s), (0., 0.))
        for current, saved in zip((c.phase, c.previous_q_command, c.memory, c._depth), snapshot):
            torch.testing.assert_close(current, saved, rtol=0., atol=0.)
        # A valid packet at the rejected timestamp can still be processed.
        packet = np.full(depth.RAW_SHAPE, np.inf, np.float32)
        packet[10:30, 20:40] = .8
        c.step(time_s=.02, **self.inputs, depth_m=packet, depth_time_s=.02)
        self.assertEqual((c.time_s, c.depth_time_s), (.02, .02))

    def test_check_reduced_grid_and_ignore_ineligible_packets(self):
        c = self.ctrl
        isolated = np.zeros(depth.RAW_SHAPE, np.float32)
        isolated[55, 87] = 1.
        with self.assertRaisesRegex(ValueError, "No usable"):
            c.step(time_s=0., **self.inputs, depth_m=isolated, depth_time_s=0.)
        self.assertIsNone(c.time_s)
        self.assertIsNone(c._depth)
        c.step(time_s=0., **self.inputs, depth_m=np.ones(depth.POLICY_SHAPE), depth_time_s=0.)
        held = c._depth
        # Repeated, out of order, and too old to accept despite a newer stamp.
        for now, stamp in ((.02, 0.), (.04, -.01), (.18, .01)):
            z, previous, fresh = c._frame(now, np.zeros(depth.RAW_SHAPE), stamp)
            self.assertIs(z, held)
            self.assertEqual(previous, 0.)
            self.assertFalse(fresh)

    def test_legacy_all_far_frame_is_unchanged(self):
        legacy = JointController(JointStudent(), frequency=3.2)
        legacy.step(time_s=0., **self.inputs, depth_m=np.zeros(depth.RAW_SHAPE), depth_time_s=0.)
        self.assertTrue((legacy._depth == depth.FAR).all())
