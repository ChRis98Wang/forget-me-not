"""Mesh optics against the analytic Toy camera and fixed geometric fixtures."""
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import depth

if importlib.util.find_spec("warp"):
    import warp as wp

    from .distill_camera import ToyCamera
    from .distill_mesh import SceneMesh, _geometry
else:
    SceneMesh = None


_KINDS = ("box", "cylinder", "sphere", "capsule_x", "capsule_y", "capsule_z")
_ROWS = np.array([
    [1.00,  .68, .040, .030, .065, 0],
    [ .75,  .05, .033, .033, .053, 1],
    [ .90, -.32, .035, .035, .070, 2],
    [ .82,  .27, .090, .025, .050, 3],
    [1.05, -.16, .030, .085, .060, 4],
    [ .81, -.56, .025, .025, .150, 5],
], dtype=np.float32)


@unittest.skipIf(SceneMesh is None, "optional Warp runtime missing")
class SceneMeshTest(unittest.TestCase):
    def test_watertight_convex_toys_and_exact_teacher_bounds(self):
        points, indices, owners = _geometry(_ROWS)
        triangles = indices.reshape(-1, 3)
        self.assertEqual(len(triangles), len(owners))
        for i, (x, y, a, b, h, _) in enumerate(_ROWS):
            faces = triangles[owners == i]
            vertices = points[faces]
            np.testing.assert_allclose(vertices.min((0, 1)), (x - a, y - b, 0.), atol=1e-6)
            np.testing.assert_allclose(vertices.max((0, 1)), (x + a, y + b, h), atol=1e-6)
            p, q, r = vertices.transpose(1, 0, 2)
            normal = np.cross(q - p, r - p)
            self.assertTrue(((normal * (p - (x, y, h / 2))).sum(1) > 0).all())
            edges = np.stack((faces, np.roll(faces, -1, axis=1)), axis=2).reshape(-1, 2)
            _, counts = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
            self.assertTrue((counts == 2).all())

    def compare(self, device, stream):
        toys = [SimpleNamespace(x=x, y=y, a=a, b=b, h=h, kind=_KINDS[int(kind)])
                for x, y, a, b, h, kind in _ROWS]
        camera = ToyCamera(toys, 9, device, 1, "off")
        origin = torch.tensor([[0., 0., .37], [.17, .03, .5]], device=device)
        rotation = torch.tensor(depth.rotation(np, [0., 3.], [7.5, 23.], [0., 11.]),
                                device=device, dtype=torch.float32)
        ids = torch.tensor([2, 8], device=device)
        ref_z, ref_n, ref_rho = camera._render(origin, rotation, ids)
        scene = SceneMesh(_ROWS, device)
        self.assertIsInstance(scene.mesh, wp.Mesh)
        z, normals, rho = scene.render(origin, rotation, ids, stream)
        self.assertEqual(z.shape, (2, depth.V25_HEIGHT, depth.V25_WIDTH))
        torch.testing.assert_close(normals.norm(dim=1), (z < depth.FAR).float(), atol=2e-6, rtol=0.)
        # Tessellation changes a few silhouette pixels. Check each toy alone,
        # so the much larger floor and sky cannot hide a missing shape.
        for i, kind in enumerate(_KINDS):
            albedo = .12 + .8 * ((37 * i + 13 * ids + 19) % 101).float() / 100.
            expected = torch.isclose(ref_rho, albedo[:, None, None])
            actual = torch.isclose(rho, albedo[:, None, None])
            self.assertGreater(int(expected.sum()), 50, kind)
            self.assertLessEqual(int((expected ^ actual).sum()), 3, kind)
            same = expected & actual
            error = (z - ref_z)[same].abs()
            self.assertLess(float(torch.quantile(error, .95)), .0003, kind)
            self.assertLess(float((normals - ref_n).norm(dim=1)[same].quantile(.99)), .08, kind)

    def test_cpu_analytic_parity(self):
        self.compare("cpu", None)

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_cuda_analytic_parity_and_stream_ownership(self):
        wp.init()
        stream = torch.cuda.Stream(device="cuda:0")
        shared = wp.stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(shared), patch.object(wp, "stream_from_torch") as wrap:
            self.compare("cuda:0", shared)
            wrap.assert_not_called()
            self.assertIs(wp.get_stream("cuda:0"), shared)

    def test_blind_zone_object_occludes_and_output_is_optical_z(self):
        origin = torch.tensor([[0., 0., .06]])
        rotation = torch.eye(3)[None]
        ids = torch.tensor([4])
        background = [.80, 0., .10, .30, .18, 0]
        foreground = [.15, 0., .05, .10, .12, 0]
        mid = (0, depth.V25_HEIGHT // 2, slice(110, 178))
        z, _, _ = SceneMesh([background], "cpu").render(origin, rotation, ids, None)
        torch.testing.assert_close(z[mid], torch.full_like(z[mid], .70))
        scene = SceneMesh([background, foreground], "cpu")
        z, n, rho = scene.render(origin, rotation, ids, None)
        self.assertTrue((z[mid] == depth.FAR).all())
        self.assertTrue((rho[mid] == 0.).all())
        self.assertTrue((n.norm(dim=1)[mid] == 0.).all())
        # A moving-mesh pass must see the invalid foreground depth, otherwise
        # it can incorrectly reveal a robot part *behind* the occluding toy.
        z, n, rho = scene.render(origin, rotation, ids, None, keep_near=True)
        torch.testing.assert_close(z[mid], torch.full_like(z[mid], .10))
        torch.testing.assert_close(n[:, 2][mid], torch.full_like(z[mid], -1.))
        expected = .12 + .8 * ((37 + 13 * 4 + 19) % 101) / 100.
        torch.testing.assert_close(rho[mid], torch.full_like(z[mid], expected))

    def test_finite_floor_and_empty_dispatch(self):
        scene = SceneMesh(np.empty((0, 6)), "cpu")
        origin = torch.tensor([[0., 0., .6], [5.1, 0., .6], [0., 3.1, .6]])
        rotation = torch.tensor(depth.rotation(np, 0., 90., 0.), dtype=torch.float32).expand(3, 3, 3)
        ids = torch.arange(3)
        z, normals, rho = scene.render(origin, rotation, ids, None)
        mid = (slice(None), depth.V25_HEIGHT // 2, depth.V25_WIDTH // 2)
        torch.testing.assert_close(z[mid], torch.tensor([.6, depth.FAR, depth.FAR]))
        torch.testing.assert_close(rho[mid], torch.tensor([.55, 0., 0.]))
        torch.testing.assert_close(normals[:, 2][mid], torch.tensor([-1., 0., 0.]))
        empty = scene.render(origin[:0], rotation[:0], ids[:0], None)
        self.assertTrue(all(len(t) == 0 for t in empty))

    def test_refuse_malformed_shape_ids_and_dimensions(self):
        for rows in ([[1., .1, .02, .02, .04, 6]], [[1., .1, -.02, .02, .04, 1]],
                     [[1., .1, .02, .02, np.nan, 2]], [[1., .1, .02, .02, .04]]):
            with self.assertRaises(ValueError):
                SceneMesh(rows, "cpu")
