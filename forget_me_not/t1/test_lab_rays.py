"""Geometry/stream checks for the optional Isaac Lab V25 renderer."""
import importlib.util
import unittest

import mujoco
import numpy as np
import torch

from . import challenges, depth, lab_tof
from .env import _layout, _scene

if importlib.util.find_spec("warp"):
    from . import lab_rays
else:
    lab_rays = None


@unittest.skipIf(lab_rays is None, "optional Warp runtime missing")
class RayTests(unittest.TestCase):
    def reference(self, challenge, device):
        rng = np.random.default_rng(9)
        if challenge:
            levels = [0., .5, 1., 1.8 if challenge == "bridge" else .8]
            grid = [challenges.layout(challenge, rng, d, .5) for d in levels]
        else:
            grid = [_layout(rng, d, .5) for d in (.1, .5, 1., .7)]
        boxes = np.array(grid, dtype=np.float32)
        stone = np.array([False, False, not challenge, not challenge])
        ids = np.array([2, 0, 3], dtype=np.int64)
        pose = np.array([[.28, 0., .37], [.35, .03, .4], [.82, -.04, .74]], dtype=np.float32)
        rotation = depth.rotation(np, np.array([0., 2., -1.]), np.array([7.5, 17., 28.]),
                                  np.array([0., -5., 15.])).astype(np.float32)
        args = [torch.as_tensor(x, device=device) for x in (pose, rotation, boxes, stone, ids)]
        z, normals, reflect = lab_rays.render(*args, challenge)
        only, none1, none2 = lab_rays.render(*args, challenge, depth_only=True)
        self.assertIsNone(none1)
        self.assertIsNone(none2)
        torch.testing.assert_close(only, z, atol=0., rtol=0.)
        self.assertEqual(z.shape, (3, 190, 288))
        self.assertEqual(normals.shape, (3, 3, 190, 288))
        self.assertTrue(((reflect >= 0.) & (reflect <= 1.)).all())
        torch.testing.assert_close(normals.norm(dim=1), (z < 6.).float(), atol=2.e-6, rtol=0.)
        policy = lab_tof.reduce_depth(z)
        for j, i in enumerate(ids):
            model = _scene(boxes[i] if challenge or stone[i] else [], challenge)
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)
            exact = depth.render(model, data, pose=(pose[j], rotation[j]), pitch_deg=0.,
                                 mount=np.zeros(3), camera="tof_v25", raw=True)
            np.testing.assert_allclose(z[j].cpu().numpy(), exact, atol=2.e-5, rtol=2.e-5)
            np.testing.assert_allclose(policy[j].cpu().numpy(), depth.preprocess_tof(exact, camera="tof_v25"),
                                       atol=2.e-5, rtol=2.e-5)

    def test_mujoco_parity(self):
        for course in (None, "bridge", "toys"):
            with self.subTest(course=course):
                self.reference(course, "cpu")

    def test_depth_only_batch_output_budget_and_faults(self):
        # One depth plane per lane versus the five planes of the full output.
        self.assertLessEqual(lab_rays.render_chunk(True), 5 * lab_rays.render_chunk(False))
        for lanes in ([], [0, -1, 3]):
            b = len(lanes)
            args = (torch.zeros(b, 3), torch.eye(3).expand(b, 3, 3), torch.empty(1, 0, 5),
                    torch.tensor([False]), torch.tensor(lanes, dtype=torch.long))
            z, norm, rho = lab_rays.render(*args)
            only, none1, none2 = lab_rays.render(*args, depth_only=True)
            self.assertIsNone(none1)
            self.assertIsNone(none2)
            torch.testing.assert_close(only, z, atol=0., rtol=0., equal_nan=True)
            self.assertTrue(only[1:].isnan().all())
            self.assertFalse(norm[1:].any() or rho[1:].any())

    def test_normals_floor_and_tall_toy_fallback(self):
        pose, rot = torch.tensor([[0., 0., .5]]), torch.eye(3)[None]
        layout = torch.tensor([[[1., 0., .1, .2, .75]]])
        z, normal, _ = lab_rays.render(pose, rot, layout, torch.tensor([False]), torch.tensor([0]), "toys")
        only, _, _ = lab_rays.render(pose, rot, layout, torch.tensor([False]), torch.tensor([0]),
                                     "toys", depth_only=True)
        torch.testing.assert_close(only, z, atol=0., rtol=0.)
        self.assertAlmostEqual(z[0, 94, 144].item(), .9, places=5)
        torch.testing.assert_close(normal[0, :, 94, 144], torch.tensor([0., 0., -1.]))
        torch.testing.assert_close(normal[0, :, -1, 144], torch.tensor([0., -1., 0.]))
        self.assertEqual(z[0, 0, 0].item(), 6.)

    def test_short_return_does_not_reveal_surface_behind_it(self):
        eye, rot = torch.tensor([[0., 0., .5]]), torch.eye(3)[None]
        boxes = torch.tensor([[[.2, 0., .05, .2, .75], [1., 0., .1, .2, .75]]])
        z, normals, rho = lab_rays.render(eye, rot, boxes, torch.tensor([False]), torch.tensor([0]), "bridge")
        self.assertEqual(z[0, 94, 144].item(), 6.)
        self.assertEqual(normals[0, :, 94, 144].norm().item(), 0.)
        self.assertEqual(rho[0, 94, 144].item(), 0.)

    def test_grid_does_not_drop_occluders(self):
        rng = np.random.default_rng(44)
        grid = torch.tensor(np.stack([challenges.layout("toys", rng, 1., .5) for _ in range(3)]),
                            dtype=torch.float32)
        # The additional object behind the camera forces the all-box path.
        fallback = torch.cat((grid, torch.tensor([[[-9., 0., .4, .2, 1.]]]).expand(3, 1, 5)), dim=1)
        eye = torch.tensor([[.4, .1, .3], [1.6, -.05, .44], [2.9, .1, .28]])
        rot = torch.tensor(depth.rotation(np, 1., [11., 20., 48.], [0., 7., -10.]), dtype=torch.float32)
        mask = torch.zeros(3, dtype=torch.bool)
        ids = torch.tensor([1, 2, 0])
        fast = lab_rays.render(eye, rot, grid, mask, ids, "toys")
        slow = lab_rays.render(eye, rot, fallback, mask, ids, "toys")
        for sample, target in zip(fast, slow):
            torch.testing.assert_close(sample, target)

    def test_no_boxes_and_no_exposures(self):
        for b in (0, 1):
            z, _, _ = lab_rays.render(torch.zeros(b, 3), torch.eye(3).expand(b, 3, 3),
                                      torch.empty(1, 0, 5), torch.tensor([False]), torch.arange(b))
            self.assertEqual(z.shape, (b, 190, 288))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for Torch interop")
    def test_current_cuda_stream(self):
        with torch.cuda.stream(torch.cuda.Stream()):
            self.reference("toys", "cuda")
