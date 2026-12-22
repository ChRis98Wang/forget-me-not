"""Toy teacher geometry and student 10 Hz V25 observation contract."""
import gc
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import mujoco
import numpy as np
import torch

from . import depth, lab_tof

if importlib.util.find_spec("warp"):
    import warp as wp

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
            SimpleNamespace(x=.82, y=.27, a=.09, b=.025, h=.05, kind="capsule_x"),
            SimpleNamespace(x=1.05, y=-.16, a=.03, b=.085, h=.06, kind="capsule_y"),
            SimpleNamespace(x=.81, y=-.56, a=.025, b=.025, h=.15, kind="capsule_z"),
        ]
        model = mujoco.MjModel.from_xml_string("""
            <mujoco><worldbody><body name="BASELINK"/>
                <geom type="plane" size="5 3 .1"/>
                <geom type="box" pos="1 .68 .0325" size=".04 .03 .0325"/>
                <geom type="cylinder" pos=".75 .05 .0265" size=".033 .0265"/>
                <geom type="sphere" pos=".90 -.32 .035" size=".035"/>
                <geom type="capsule" fromto=".755 .27 .025 .885 .27 .025" size=".025"/>
                <geom type="capsule" fromto="1.05 -.215 .03 1.05 -.105 .03" size=".03"/>
                <geom type="capsule" fromto=".81 -.56 .025 .81 -.56 .125" size=".025"/>
            </worldbody></mujoco>""")
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        origin = torch.tensor([[0., 0., .37], [.17, .03, .5]], device=device)
        rotation = torch.tensor(depth.rotation(np, [0., 3.], [7.5, 23.], [0., 11.]),
                                device=device, dtype=torch.float32)
        camera = ToyCamera(toys, 2, device, 1, "off")
        z, normals, rho = camera._render(origin, rotation, torch.arange(2, device=device))
        self.assertTrue(((rho >= 0.) & (rho <= 1.)).all())
        for i in range(len(toys)):
            albedo = .12 + .8 * ((i * 37 + 19) % 101) / 100.
            self.assertTrue(torch.isclose(rho[0], rho.new_tensor(albedo)).any(), toys[i].kind)
        torch.testing.assert_close(normals.norm(dim=1), (z < 6.).float(), atol=2.e-6, rtol=0.)
        for lane in range(2):
            q = (origin[lane].cpu().numpy(), rotation[lane].cpu().numpy())
            want = depth.render(model, data, pose=q, pitch_deg=0., mount=np.zeros(3), camera="tof_v25", raw=True)
            np.testing.assert_allclose(z[lane].cpu().numpy(), want, atol=2.e-5, rtol=2.e-5)

    def test_teacher_field_parity(self):
        self.reference("cpu")

    def test_shared_stream_is_borrowed_and_standalone_stream_is_retained(self):
        camera = ToyCamera([], 1, "cpu", 17, "off")
        camera.device = torch.device("cuda:0")
        shared = Mock(device=camera.device, cuda_stream=123)
        other = Mock(device=camera.device, cuda_stream=456)
        bound = SimpleNamespace(cuda_stream=123)
        with patch.object(wp, "get_stream", return_value=bound), \
                patch.object(torch.cuda, "current_stream", side_effect=[shared, other, shared, other]), \
                patch.object(wp, "stream_from_torch") as wrap:
            self.assertIs(camera._stream(), bound)
            wrap.assert_not_called()
            self.assertIs(camera._stream(), wrap.return_value)
            self.assertIs(camera._stream(), bound)
            self.assertIs(camera._stream(), wrap.return_value)
            wrap.assert_called_once_with(other)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_teacher_field_torch_stream(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            self.reference("cuda:0")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_capture_after_render_and_layout_rebuild(self):
        wp.init()
        stream = torch.cuda.Stream(device="cuda:0")
        shared = wp.stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(shared):
            src = torch.zeros(1, device="cuda:0")
            dst = torch.empty_like(src)
            x, y = wp.from_torch(src), wp.from_torch(dst)
            for layout in (1, 2):
                # Build the BVH, render, and release the old camera before
                # capturing again on the stream held by the training loop.
                self.reference("cuda:0")
                gc.collect()
                self.assertIs(wp.get_stream("cuda:0"), shared)
                with wp.ScopedCapture(stream=shared, capture_mode=wp.CaptureMode.THREAD_LOCAL) as capture:
                    wp.copy(y, x)
                src.fill_(layout)
                wp.capture_launch(capture.graph)
                self.assertEqual(dst.item(), layout)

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
