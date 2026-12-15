import argparse
import math
import unittest

import mujoco
import numpy as np

from forget_me_not.t1.depth import (
    FAR, MOUNT, NEAR, add_camera_args, apply_camera_args, camera_pose, preprocess_tof, render,
)


def _scene(terrain):
    xml = f"""<mujoco><worldbody>
        <body name="BASELINK" pos="0 0 0.4">
          <freejoint/>
          <geom type="sphere" size=".1" group="1"/>
          <body name="leg" pos=".65 0 0">
            <geom type="box" size=".05 1 1" group="1"/>
          </body>
        </body>
        {terrain}
    </worldbody></mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


class DepthTest(unittest.TestCase):
    def test_camera_overrides_and_checkpoint_defaults(self):
        parser = argparse.ArgumentParser()
        add_camera_args(parser)
        config = {}
        apply_camera_args(config, parser.parse_args([]))
        self.assertEqual(camera_pose(**config), (MOUNT, 25.))
        apply_camera_args(config, parser.parse_args("--mount .29 -.01 .02 --pitch-deg 0".split()))
        self.assertEqual(camera_pose(**config), ((.29, -.01, .02), 0.))
        # Old custom mount must not silently take precedence over another preset.
        apply_camera_args(config, parser.parse_args(["--camera", "tof_main"]))
        self.assertEqual(camera_pose(**config), ((.286, 0., -.014), 7.5))
        apply_camera_args(config, parser.parse_args(["--pitch-deg", "-2"]))
        apply_camera_args(config, parser.parse_args([]))
        self.assertEqual(camera_pose(**config), ((.286, 0., -.014), -2.))

    def test_camera_faults(self):
        for invalid in (dict(camera="unknown"), dict(mount=[0., 0.]), dict(mount=[0., np.nan, 0.]),
                        dict(mount=[286, 0, -14]), dict(pitch_deg=np.inf), dict(pitch_deg=91.)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                camera_pose(**invalid)

    def test_front_window_occlusion_and_body_pitch(self):
        m, d = _scene("""
            <geom type="box" pos="2.1 0 .5" size=".1 3 2"/>
            <geom type="box" pos="1.1 .3 .4" size=".1 .16 .35"/>
        """)
        mount, pitch = camera_pose("tof_main")
        # Pitch the entire body up by 7.5 degrees. Optical Z now points along
        # world X, and the mount translation must rotate with the body too.
        a = math.radians(pitch)
        d.qpos[3:7] = (math.cos(a / 2), 0, -math.sin(a / 2), 0)
        mujoco.mj_forward(m, d)
        z = render(m, d, mount=mount, pitch_deg=pitch)
        origin_x = mount[0] * math.cos(a) - mount[2] * math.sin(a)
        self.assertAlmostEqual(z[20, 20], 1 - origin_x, places=5)
        np.testing.assert_allclose(z[:, 36:], 2 - origin_x, atol=1e-6)

    def test_floor_and_pitch(self):
        m, d = _scene('<geom type="plane" size="0 0 .1"/>')
        z = render(m, d)
        self.assertEqual(z.dtype, np.float32)
        self.assertEqual(z.shape, (42, 72))
        self.assertTrue(np.all(z[0] == FAR))
        self.assertTrue(np.all(np.diff(z[:, 35]) <= 0))
        bottom_v = math.tan(math.radians(29)) * 41 / 42
        a = math.radians(25)
        expected = (0.4 + MOUNT[2]) / (math.sin(a) + bottom_v * math.cos(a))
        np.testing.assert_allclose(z[-1], expected, atol=1e-6)
        self.assertLess(z[-1, 0], render(m, d, pitch_deg=0)[-1, 0])

    def test_occlusion_optical_z_and_yaw(self):
        m, d = _scene("""
            <geom type="box" pos="2.1 0 .5" size=".1 3 2"/>
            <geom type="box" pos="1.1 .3 .5" size=".1 .16 .3"/>
        """)
        z = render(m, d, pitch_deg=0)
        # Left obstacle at +Y; group 1 leg closer to camera must be invisible.
        self.assertAlmostEqual(z[20, 20], 1 - MOUNT[0], places=5)
        np.testing.assert_allclose(z[:, 36:], 2 - MOUNT[0], atol=1e-6)
        d.qpos[3:7] = (0, 0, 0, 1)  # yaw 180 degrees
        mujoco.mj_forward(m, d)
        self.assertTrue(np.all(render(m, d) == FAR))

    def test_tof_units_and_invalid_values(self):
        raw = np.full((190, 288), 1750, dtype=np.uint16)
        np.testing.assert_allclose(preprocess_tof(raw, scale=0.001), 1.75)
        self.assertEqual(raw[0, 0], 1750)
        axial = np.ones((42, 72))
        axial[0, :6] = (0, -1, np.inf, np.nan, 0.01, 100)
        np.testing.assert_array_equal(preprocess_tof(axial)[0, :6], [FAR] * 4 + [NEAR, FAR])
        with self.assertRaises(ValueError):
            preprocess_tof(raw[:, :, None])
        with self.assertRaises(ValueError):
            preprocess_tof(raw, scale=-1)

    def test_radial_and_calibrated_crop(self):
        v, u = np.indices((190, 288))
        ranges = 2 * np.sqrt(1 + ((u - 140) / 200) ** 2 + ((v - 90) / 200) ** 2)
        z = preprocess_tof(ranges, radial=True, intrinsics=(200, 200, 140, 90))
        np.testing.assert_allclose(z[8:-8, 12:-12], 2, atol=1e-6)
        self.assertTrue(np.all(z[:, 0] == FAR))
