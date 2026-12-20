"""Sensor geometry, raw-to-policy sampling and deployment for the V25 preset."""
import argparse
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import depth
from .inference import T1Controller
from .policy import T1Policy
from .test_depth import _scene
from .test_inference import _tick


def _matrix(roll, pitch, yaw):
    r, p, y = np.deg2rad([roll, pitch, yaw])
    rx = np.array([[1, 0, 0], [0, np.cos(r), -np.sin(r)], [0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0], [np.sin(y), np.cos(y), 0], [0, 0, 1]])
    return rz @ ry @ rx


class V25DepthTest(unittest.TestCase):
    def test_camera_switch_and_saved_pose(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--vision-dr")
        depth.add_camera_args(parser)
        args = parser.parse_args(["--vision-dr", "v25"])
        for source in ("legacy", "tof_main", "tof_v25"):
            cfg = dict(camera=source, mount=[.3, .01, -.02], pitch_deg=11.)
            depth.apply_camera_args(cfg, args)
            self.assertEqual(cfg["camera"], "tof_v25")
            expected = depth.camera_pose("tof_main") if source == "legacy" else ((.3, .01, -.02), 11.)
            self.assertEqual(depth.camera_pose(**cfg), expected)
        with self.assertRaisesRegex(ValueError, "tof_v25"):
            depth.apply_camera_args(dict(vision_dr="v25"), parser.parse_args(["--camera", "tof_main"]))

    def test_foreground_and_invalid_returns(self):
        raw = np.full((190, 288), 2., np.float32)
        # No centre sample hits the first foreground. One isolated spike in
        # the second bin cannot create a fake obstacle. Reject whole holes.
        raw[:2, 0] = .55
        raw[2, 6] = .35
        raw[:5, 8:12] = .1
        raw[:5, 12:16] = np.nan
        for name in depth.CAMERAS:
            z = depth.preprocess_tof(raw, camera=name)
            np.testing.assert_allclose(z[0, :4], [.55, 2., 6., 6.], atol=1.e-6)
        for bad in (dict(raw=raw.T), dict(raw=raw, scale=.001), dict(raw=raw, radial=True),
                    dict(raw=raw, intrinsics=(1., 1., 1., 1.))):
            with self.assertRaises(ValueError):
                depth.preprocess_tof(**bad, camera="tof_v25")

    def test_raycast_matches_full_sensor_projection(self):
        # World X=2 wall, camera translated and rotated relative to a moving body.
        m, d = _scene('<geom type="box" pos="2.1 0 0" size=".1 20 20"/>')
        xyz, body = np.array([.1, .2, .4]), _matrix(2., -4., 3.)
        mount, pitch = depth.camera_pose("tof_v25")
        v, u = np.indices((190, 288))
        points = np.stack((np.ones_like(u), (143.5-u)/144 * np.tan(np.deg2rad(56)),
                           (94.5-v)/95 * np.tan(np.deg2rad(41))), axis=-1)
        rays, lengths = depth._rays(0., camera="tof_v25", raw=True)
        self.assertEqual(rays.shape, (190*288, 3))
        np.testing.assert_allclose(rays * lengths[:, None],
                                   points.reshape(-1, 3))
        for roll, yaw in ((0., 0.), (5., -7.)):
            dx = points @ (body @ _matrix(roll, pitch, yaw))[0]
            raw = (2. - (xyz + body @ mount)[0]) / dx
            rendered = depth.render(m, d, camera="tof_v25", pose=(xyz, body), roll_deg=roll, yaw_deg=yaw)
            np.testing.assert_allclose(rendered, depth.preprocess_tof(raw, camera="tof_v25"), atol=1e-6)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
    def test_jax_batched_rotation(self):
        import jax
        import jax.numpy as jnp
        angles = np.array([3., -2.])
        expected = np.stack([_matrix(r, 9., -r) for r in angles])
        fn = jax.jit(lambda r: depth.rotation(jnp, r, 9., -r))
        np.testing.assert_allclose(fn(angles), expected, atol=1e-6)
        np.testing.assert_allclose(depth.rotation(np, angles, 9., -angles), expected, atol=1e-10)

    def test_clean_simulation_and_sensor_match_for_all_presets(self):
        m, d = _scene('<geom type="plane" size="0 0 .1"/><geom type="box" pos="1 .15 .1" size=".08 .14 .1"/>')
        for name in depth.CAMERAS:
            raw = depth.render(m, d, camera=name, raw=True)
            self.assertEqual(raw.shape, (190, 288))
            np.testing.assert_array_equal(depth.render(m, d, camera=name), depth.preprocess_tof(raw, camera=name))

    def test_cnn_scaling(self):
        values = torch.tensor([.25, 3.125, 6.])
        torch.testing.assert_close(T1Policy(camera="tof_v25").encode_depth(values), torch.tensor([-1., 0., 1.]))
        torch.testing.assert_close(T1Policy(camera="tof_main").encode_depth(values), (values.clamp(.2, 4.)-2.1)/1.9)

    def test_controller_accepts_raw_for_v25_checkpoint_only(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        model = T1Policy(camera="tof_v25")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.pt"
            cfg = dict(camera="tof_v25", duty=.6, frequency=1.65)
            torch.save(dict(profile="small", env=cfg, model=model.state_dict()), path)
            ctrl = T1Controller.from_checkpoint(path)
        self.assertEqual(ctrl.policy.camera, "tof_v25")
        raw = np.linspace(.25, 6., 190*288).reshape(190, 288)
        with self.assertRaises(ValueError):
            _tick(T1Controller(T1Policy()), 0., 0., depth_m=raw)
        with self.assertRaises(ValueError):
            _tick(ctrl, 0., 0., depth_m=raw.T)
        angles = _tick(ctrl, 0., 0., depth_m=raw)
        processed = depth.preprocess_tof(raw, camera="tof_v25")
        np.testing.assert_array_equal(ctrl._depth[0].numpy(), processed)
        np.testing.assert_array_equal(_tick(T1Controller(model), 0., 0., depth_m=processed), angles)
