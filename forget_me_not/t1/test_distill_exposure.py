"""Timing is sensor metadata. A freeze or repeated exposure never writes a token."""
import importlib.util
import unittest

import numpy as np
import torch

from . import gait, lab_tof

if importlib.util.find_spec("warp"):
    from .distill_camera import ToyCamera
else:
    ToyCamera = None


class ExposureTest(unittest.TestCase):
    @unittest.skipIf(ToyCamera is None, "optional Warp runtime missing")
    def test_link_mesh_follows_delayed_image_including_after_partial_reset(self):
        from unittest.mock import Mock
        robot = Mock()
        cam = ToyCamera([], 2, "cpu", 34, mesh=True, robot_mesh=robot)
        cam.visual.schedule = lambda ids, ticks: (np.full(len(ids), 3), np.zeros(len(ids), bool))
        p = torch.tensor([[0., 0., .4]]).repeat(2, 1)
        r = torch.eye(3).repeat(2, 1, 1)
        for tick in range(11):
            joints = torch.full((2, 14), float(tick))
            robot.reset_mock()
            _, fresh = cam.capture(p, r, torch.zeros_like(p), [False, tick == 4], tick, joints=joints)
            if not fresh.any():
                robot.render.assert_not_called()
                continue
            expected = tick - torch.round(cam.depth_age_s[fresh] / gait.DT)
            robot.render.assert_called_once()
            torch.testing.assert_close(robot.render.call_args.args[0], expected[:, None].expand(-1, 14))
        self.assertEqual(robot.render.call_args.args[0][0, 0], 7.)

    def test_schedule_matches_device_jitter_and_actual_frozen_images(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            sensor = lab_tof.ActiveToF(32, 34, device)
            params = sensor.reset([True] * 32, 30_000)
            jitter = frozen = False
            lanes = np.arange(32)
            previous = sensor.previous.clone()
            for tick in range(0, 50, 5):
                delay, hold = sensor.schedule(lanes, np.full(32, tick))
                np.testing.assert_array_equal(delay, sensor.latency().cpu().numpy())
                jitter |= bool((delay != params["latency"]).any())
                frozen |= bool(hold.any())
                image = sensor.capture(torch.full_like(previous, 1. + tick * .05))
                np.testing.assert_array_equal(hold, image.eq(previous).flatten(1).all(1).cpu().numpy())
                previous = image
            self.assertTrue(jitter and frozen)

    @unittest.skipIf(ToyCamera is None, "optional Warp runtime missing")
    def test_delivered_stamp_and_image_match_through_repeats_freezes_and_partial_reset(self):
        n = 4
        cam = ToyCamera([], n, "cpu", 34)
        cam.track_exposure = True
        p = torch.zeros(n, 3)
        r = torch.eye(3).expand(n, 3, 3)
        rendered = torch.full((n,), -1.)

        def render(origin, optical, ix):
            rendered[ix] = (origin[:, 0] - cam.offset[ix, 0]) / gait.DT
            z = (1. + origin[:, 0, None, None]).expand(-1, 42, 72)
            return z, None, None

        cam._render = render
        ages = []
        for tick in range(46):
            reset = [False, False, tick == 17, False]
            p[:, 0] = tick * gait.DT
            image, fresh = cam.capture(p, r, p, reset, 30_000 + tick)
            age = cam.depth_age_s
            ages.append(age)
            self.assertEqual(cam.fresh_ids, fresh.nonzero().flatten().tolist())
            torch.testing.assert_close(age, (tick - rendered) * gait.DT, atol=1.e-6, rtol=0.)
            if tick == 0:
                self.assertTrue(fresh.all())
            else:
                torch.testing.assert_close(previous[~fresh], image[~fresh])
                torch.testing.assert_close(age[~fresh], ages[-2][~fresh] + gait.DT)
            if tick == 5:
                # Lane 0 duplicates the primed frame. Lane 1 has one tick of jitter.
                self.assertEqual(fresh.tolist(), [False, True, False, True])
                torch.testing.assert_close(age, torch.tensor([.10, .08, .10, .06]))
                self.assertEqual(cam.visual.steps.tolist(), [10] * n)
            if tick == 17:
                self.assertEqual(cam.fresh_ids, [2])
                self.assertEqual(age[2], 0.)
            if tick == 40:
                self.assertFalse(fresh[3])  # enhanced-mode probabilistic freeze
                self.assertGreater(age[3], .12)
            previous = image
        torch.testing.assert_close(ages[0], torch.zeros(n))

    @unittest.skipIf(ToyCamera is None, "optional Warp runtime missing")
    def test_edge_mixing_speed_matches_exposure_and_legacy_uses_delivery(self):
        for track in (True, False):
            cam = ToyCamera([], 4, "cpu", 34)
            cam.track_exposure = track
            p = torch.zeros(4, 3)
            r = torch.eye(3).expand(4, 3, 3)
            observed = torch.full((4,), -1.)
            capture = cam.visual.capture

            def expose(z, ix, **kwargs):
                observed[ix] = kwargs["speed"]
                return capture(z, ix, **kwargs)

            cam.visual.capture = expose
            cam._render = lambda origin, optical, ix: (torch.ones(len(ix), 42, 72), None, None)
            for tick in range(46):
                observed.fill_(-1.)
                speed = torch.arange(4) * .1 + tick * .01
                v = torch.stack((-.6 * speed, .8 * speed, torch.ones(4)), -1)
                _, fresh = cam.capture(p, r, v, [False, False, tick == 17, False], 30_000 + tick)
                expected = speed - .01 * cam.depth_age_s / gait.DT if track else speed
                torch.testing.assert_close(observed[fresh], expected[fresh])
                self.assertTrue(observed[~fresh].eq(-1.).all())
                if tick == 17 and track:
                    torch.testing.assert_close(cam._speeds[2], speed[2].expand_as(cam._speeds[2]))

    @unittest.skipIf(ToyCamera is None, "optional Warp runtime missing")
    def test_clean_sensor_and_legacy_cadence(self):
        p, r = torch.zeros(1, 3), torch.eye(3)[None]
        for preset in ("off", "v25"):
            cam = ToyCamera([], 1, "cpu", 34, preset)
            self.assertFalse(cam.track_exposure)
            cam.track_exposure = preset == "off"
            cam._render = lambda *args: (torch.ones(1, 42, 72), None, None)
            for tick in range(11):
                _, fresh = cam.capture(p, r, p, [False], 30_000 + tick)
                self.assertEqual(bool(fresh[0]), tick % 5 == 0)
                if cam.track_exposure:
                    self.assertAlmostEqual(float(cam.depth_age_s[0]), tick % 5 * gait.DT)
