"""Play must display the same exposure the student receives."""
import importlib.util
import unittest
from unittest.mock import Mock, patch

import torch

from . import depth, gait, lab_tof

if importlib.util.find_spec("warp"):
    from .distill_camera import ToyCamera
else:
    ToyCamera = None


@unittest.skipIf(ToyCamera is None, "optional Warp runtime missing")
class RawPreviewTest(unittest.TestCase):
    def capture(self, camera, tick, reset=False):
        pose = torch.tensor([[0., 0., .4]])
        return camera.capture(pose, torch.eye(3)[None], torch.zeros_like(pose), [reset], 30_000 + tick)

    def test_preview_is_opt_in_for_single_lane_unfused_play(self):
        for count, fused in ((2, False), (1, True)):
            camera = ToyCamera([], count, "cpu", 34, fused_tof=fused)
            self.assertIsNone(camera.raw_image)
            self.assertIsNone(camera.visual.raw_preview)
            with self.assertRaises(ValueError):
                camera.enable_preview()
        camera = ToyCamera([], 1, "cpu", 34)
        camera._render = Mock(return_value=(torch.ones(1, 190, 288), None, None))
        self.capture(camera, 0)
        with self.assertRaises(RuntimeError):
            camera.enable_preview()

    def test_raw_reduces_to_same_policy_frame_through_holds_and_reset(self):
        for dr in ("off", "v25"):
            for mesh in (False, True):
                with self.subTest(dr=dr, mesh=mesh):
                    camera, ref = [ToyCamera([], 1, "cpu", 34, dr, mesh=mesh) for _ in range(2)]
                    z = torch.ones(1, 190, 288)
                    z[:, :2] = .01  # Too close, even without noise.
                    camera._render = Mock(return_value=(z, None, None))
                    ref._render = Mock(return_value=(z, None, None))
                    camera.enable_preview()
                    for tick in range(13):
                        z[:, 2:] = 1. + tick * .1
                        frame, fresh = self.capture(camera, tick, reset=tick == 12)
                        target, expected = self.capture(ref, tick, reset=tick == 12)
                        self.assertTrue(frame.equal(target) and fresh.equal(expected))
                        self.assertEqual(camera._render.call_count, ref._render.call_count)
                        raw = camera.raw_image
                        self.assertEqual(raw.shape, (1, 190, 288))
                        self.assertTrue(raw[:, :2].eq(depth.FAR).all())
                        self.assertTrue(lab_tof.reduce_depth(raw).equal(frame))
                        if mesh:
                            self.assertEqual(camera.preview_fresh, fresh.item())
                            self.assertAlmostEqual(camera.preview_age_s, camera.depth_age_s[0].item())
                        if tick in (0, 12):
                            self.assertTrue(camera.preview_fresh)
                            self.assertEqual(camera.preview_age_s, 0.)
                        if tick == 0:
                            if dr == "v25":
                                self.assertTrue(raw[:, 2:].eq(depth.FAR).any())  # Dropout
                                valid = raw[raw < depth.FAR]
                                self.assertGreater(valid.max().item(), valid.min().item())  # Noise
                            else:
                                self.assertTrue(raw[:, 2:].eq(1.).all())
                        elif tick == 12:
                            self.assertTrue(fresh.item() and not raw.equal(previous))
                        elif not fresh.item():
                            self.assertTrue(raw.equal(previous))
                        if dr == "v25" and mesh and tick == 5:
                            self.assertFalse(fresh.item())  # Duplicate primed exposure
                        previous = raw.clone()

    def test_legacy_freeze_holds_both_resolutions(self):
        camera = ToyCamera([], 1, "cpu", 34)
        camera.enable_preview()
        z = torch.ones(1, 190, 288)
        camera._render = Mock(return_value=(z, None, None))
        with patch.object(lab_tof, "_frozen", lambda frame, strength, steps: steps > 0):
            first, _ = self.capture(camera, 0)
            raw = camera.raw_image.clone()
            z.fill_(2.)
            for tick in range(1, 6):
                frame, _ = self.capture(camera, tick)
            self.assertEqual(camera._render.call_count, 2)
            self.assertTrue(camera.raw_image.equal(raw) and frame.equal(first))
            self.assertFalse(camera.preview_fresh)
            self.assertAlmostEqual(camera.preview_age_s, 5 * gait.DT)
            frame, _ = self.capture(camera, 6, reset=True)
            self.assertTrue(camera.preview_fresh)
            self.assertEqual(camera.preview_age_s, 0.)
            self.assertFalse(camera.raw_image.equal(raw))
            self.assertTrue(lab_tof.reduce_depth(camera.raw_image).equal(frame))
