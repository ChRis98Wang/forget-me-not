"""Toy teacher geometry and student 10 Hz V25 observation contract."""
import importlib.util
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch

from . import depth, lab_tof

if importlib.util.find_spec("warp"):
    from .distill_camera import ToyCamera
else:
    ToyCamera = None


@unittest.skipIf(ToyCamera is None, "optional Warp runtime missing")
class ToyCameraTest(unittest.TestCase):
    def reference(self, device):
        toys = [
            SimpleNamespace(x=1., y=.68, a=.04, b=.03, h=.065, kind="box"),
            SimpleNamespace(x=.75, y=.05, a=.033, b=.033, h=.053, kind="cylinder"),
            SimpleNamespace(x=.90, y=-.32, a=.035, b=.035, h=.070, kind="sphere"),
        ]
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body name="BASELINK"/>
                <geom type="plane" size="5 3 .1"/>
                <geom type="box" pos="1 .68 .0325" size=".04 .03 .0325"/>
                <geom type="cylinder" pos=".75 .05 .0265" size=".033 .0265"/>
                <geom type="sphere" pos=".90 -.32 .035" size=".035"/>
            </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        origin = torch.tensor([[0., 0., .37], [.17, .03, .5]], device=device)
        rotation = torch.tensor(depth.rotation(np, [0., 3.], [7.5, 23.], [0., 11.]),
                                device=device, dtype=torch.float32)
        camera = ToyCamera(toys, 2, device, 1, "off")
        z, normals, rho = camera._render(origin, rotation, torch.arange(2, device=device))
        self.assertTrue(((rho >= 0.) & (rho <= 1.)).all())
        torch.testing.assert_close(normals.norm(dim=1), (z < 6.).float(), atol=2.e-6, rtol=0.)
        for lane in range(2):
            q = (origin[lane].cpu().numpy(), rotation[lane].cpu().numpy())
            want = depth.render(model, data, pose=q, pitch_deg=0., mount=np.zeros(3), camera="tof_v25", raw=True)
            np.testing.assert_allclose(z[lane].cpu().numpy(), want, atol=2.e-5, rtol=2.e-5)

    def test_teacher_field_parity(self):
        self.reference("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_teacher_field_torch_stream(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            self.reference("cuda:0")

    def test_cadence_reset_and_snapshot(self):
        camera = ToyCamera([], 2, "cpu", 17, "off")
        p = torch.tensor([[0., 0., .4], [0., 0., .4]])
        r = torch.eye(3).expand(2, 3, 3)
        first, fresh = camera.capture(p, r, p, torch.ones(2, dtype=torch.bool), 0)
        self.assertEqual(first.shape, (2, 42, 72))
        self.assertTrue(fresh.all())
        p[:, 2] = .6
        for tick in range(1, 8):
            image, fresh = camera.capture(p, r, p, [False, tick == 2], tick)
            self.assertEqual(fresh.tolist(), [tick == 5, tick in (2, 7)])
            self.assertEqual(camera.fresh_ids, fresh.nonzero().flatten().tolist())
            self.assertEqual((image == first).flatten(1).all(1).tolist(), [tick < 5, tick < 2])
        # The reset replaces even the oldest delayed pose for that lane.
        torch.testing.assert_close(camera.poses[:, :, 2], torch.full_like(camera.poses[:, :, 2], .6))

    def test_randomization_and_delay_isolation(self):
        camera = ToyCamera([], 2, "cpu", 17)
        p = torch.tensor([[0., 0., .4], [0., 0., .4]])
        r = torch.eye(3).expand(2, 3, 3)
        first, _ = camera.capture(p, r, p, [True, True], 30000)
        self.assertFalse(first[0].equal(first[1]))
        self.assertTrue(first.isfinite().all())
        p[:, 2] = .5
        updated, _ = camera.capture(p, r, p, [False, True], 30001)
        self.assertEqual(camera.fresh_ids, [1])
        self.assertTrue(first[0].equal(updated[0]))
        self.assertFalse(first[1].equal(updated[1]))
        self.assertEqual(camera.visual.steps.tolist(), [lab_tof._TICKS, lab_tof._TICKS])
        self.assertAlmostEqual(float(camera.poses[0, -1, 2]), .4)
        self.assertAlmostEqual(float(camera.poses[1, -1, 2]), .5)
