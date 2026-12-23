"""CPU Warp checks for the streaming collision buffers and periodic V25 scene."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import depth, precision_terrain

if importlib.util.find_spec("warp"):
    import warp as wp
    from . import lab_rays, lab_substeps
else:
    wp = None


@unittest.skipIf(wp is None, "optional Warp runtime missing")
class PeriodicCamera(unittest.TestCase):
    def test_both_axes_across_negative_and_positive_seams(self):
        period = precision_terrain.PERIOD
        # A compound shape straddles both coordinate seams. Exercise both
        # sides, looking along XY diagonals, from well beyond the MJCF extent.
        boxes = torch.tensor([[-.03, -.03, .03, .03, .075], [.02, -.03, .02, .03, .05],
                              [.02, .02, .02, .02, .04], [-.08, .08, .02, .04, .06]])
        canonical = boxes.clone()
        canonical[:, :2] %= period
        eye = torch.tensor([[-.7, -.7, .37], [.7, -.7, .37], [.7, .7, .37], [-.7, .7, .37]])
        rotation = torch.tensor(depth.rotation(np, 0., 18., [45., 135., -135., -45.]), dtype=torch.float32)
        terrain = canonical[None].expand(4, -1, -1)
        mask, ids = torch.zeros(4, dtype=torch.bool), torch.tensor([0, 1, 3, 2])
        reference = lab_rays.render(eye, rotation, boxes[None].expand(4, -1, -1), mask, ids, "bridge")
        shifted = eye + period * torch.tensor([[3, -4, 0], [-5, 3, 0], [-2, -3, 0], [1, 4, 0]])
        z, normal, rho = lab_rays.render(shifted, rotation, terrain, mask, ids, "toys", precision_walk=True)
        only, _, _ = lab_rays.render(shifted, rotation, terrain, mask, ids, "toys",
                                      precision_walk=True, depth_only=True)
        torch.testing.assert_close(z, only, atol=0., rtol=0.)
        for observed, expected in zip((z, normal, rho), reference):
            torch.testing.assert_close(observed, expected, atol=3.e-5, rtol=2.e-5)
        self.assertTrue(((rho != .55) & (rho > 0.)).any(2).any(1).all())

    def test_full_scene_periodic_translation_and_far_floor(self):
        boxes, _ = precision_terrain.sample_scene(np.random.default_rng(43), 9)
        scene = torch.tensor(boxes).reshape(1, -1, 5)
        eye = torch.tensor([[-.4, .2, .35], [-.4, .2, .35]])
        eye[1, :2] += precision_terrain.PERIOD * torch.tensor([5, -2])
        rotation = torch.tensor(depth.rotation(np, 0., 10., [112., 112.]), dtype=torch.float32)
        mask, ids = torch.tensor([False]), torch.tensor([0, 0])
        z, _, _ = lab_rays.render(eye, rotation, scene, mask, ids, "toys", precision_walk=True)
        self.assertTrue(z.isfinite().all())
        # Float32 origins can move rays exactly at silhouette boundaries.
        self.assertLess(((z[0] - z[1]).abs() > 1.e-4).sum(), 7)
        floor, _, _ = lab_rays.render(eye, rotation, scene[:, :0], mask, ids, "toys", precision_walk=True)
        torch.testing.assert_close(floor[0], floor[1])
        self.assertLess(floor[1, -1, 144], 1.)
        self.assertGreater((z[1] < floor[1]).sum(), 1000)


@unittest.skipIf(wp is None, "optional Warp runtime missing")
class PrecisionContacts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # The kernels operate directly on Warp arrays. Only solver construction
        # requires Isaac Lab and Newton, so stub imports when testing on CPU.
        spec = importlib.util.spec_from_file_location(__package__ + "._physics_test",
                                                      Path(__file__).with_name("lab_physics.py"))
        cls.physics = importlib.util.module_from_spec(spec)
        imports = {spec.name: cls.physics, "newton": SimpleNamespace(), "mujoco_warp": SimpleNamespace(),
                   "mujoco_warp._src": SimpleNamespace(collision_convex=None)}
        for module, name in (("mjwarp_solver", "MJWarpSolver"), ("mjwarp_solver_cfg", "MJWarpSolverCfg"),
                             ("newton_backend", "capture_graph")):
            imports["isaaclab_newton.physics." + module] = SimpleNamespace(**{name: None})
        with patch.dict(sys.modules, imports):
            spec.loader.exec_module(cls.physics)

    def test_per_limb_peaks_and_compound_owners(self):
        with wp.ScopedDevice("cpu"):
            def run(precision):
                loads, pit = torch.zeros(2, 4), torch.zeros(2, dtype=torch.int32)
                part, peaks = torch.zeros(2, 5), torch.zeros(2, 3)
                def integer(x):
                    return wp.array(np.array(x, dtype=np.int32), dtype=int)
                def solve(geom, lane, magnitude):
                    n = len(lane)
                    force = torch.zeros(n, 6)
                    force[:, 2] = torch.tensor(magnitude)
                    # 0 floor, 1..3 tiles, 4..7 feet, 8 leg/torso.
                    wp.launch(self.physics._contacts, dim=n+4, inputs=[
                        integer([n]), integer(lane), wp.array(np.array(geom, np.int32), dtype=wp.vec2i),
                        wp.zeros(n), wp.from_torch(force, dtype=wp.spatial_vector),
                        integer([0, 0, 0, 0, 1, 2, 3, 4, 5]), integer([-1]*4 + [0, 1, 2, 3, -1]),
                        integer([-1, 0, 1, 2] + [-1]*5), 0, True, wp.from_torch(loads), wp.from_torch(pit),
                        wp.from_torch(peaks), precision, integer([[1, 1, 2], [0, 1, 1]]), wp.from_torch(part)])
                solve([[1, 4], [5, 2], [0, 4], [8, 3], [6, 2], [1, 7], [7, 6]],
                      [0, 0, 0, 0, 1, 1, 1], [9., 8., 4., 22., .5, 1., 88.])
                history = torch.zeros(10, 2, 3)
                history[0] = peaks
                peaks.zero_()
                solve([[4, 2], [7, 3]], [0, 1], [1., 6.])
                history[-1] = peaks
                _, events, peak = lab_substeps.toy_contacts(torch.arange(10), history,
                                                            torch.zeros(2, 3, dtype=torch.int32))
                self.assertEqual(events.tolist(), [2 if precision else 3, 2])
                self.assertEqual(peak.tolist(), [22., 6.])
                self.assertEqual(loads.tolist(), [[4., 0., 0., 0.], [0., 0., 0., 0.]])
                return part
            self.assertEqual(run(True).tolist(), [[9., 8., 0., 0., 22.], [0., 0., .5, 6., 0.]])
            self.assertFalse(run(False).any())

    def test_stream_layout_in_place_on_selected_world_only(self):
        engine = self.physics.Physics.__new__(self.physics.Physics)
        engine.count, engine.challenge, engine.precision_walk = 2, "toys", True
        engine.tiles = torch.tensor([3, 1])
        def field(*dims):
            return wp.from_torch(torch.full((2, 5, *dims), -7.))
        engine.wm = SimpleNamespace(geom_pos=field(3), geom_size=field(3), geom_aabb=field(2, 3),
                                    geom_rbound=field())
        engine.d = SimpleNamespace(geom_xpos=field(3))
        engine.owners = wp.from_torch(torch.full((2, 2), -1, dtype=torch.int32))
        state = dict(layout=torch.tensor([[[.4, .5, .02, .025, .05], [.3, .5, .01, .01, -1.]]]*2),
                     stones=torch.zeros(2, dtype=torch.bool), toy_object=torch.ones(2, 2, dtype=torch.int32))
        fields = [*vars(engine.wm).values(), engine.d.geom_xpos]
        pointers = [f.ptr for f in fields]
        engine.update_layout(torch.tensor([1]), state)
        self.assertEqual([f.ptr for f in fields], pointers)
        for f in fields:
            self.assertTrue((wp.to_torch(f)[0] == -7.).all())
            self.assertTrue((wp.to_torch(f)[1, [0, 2, 4]] == -7.).all())
        self.assertEqual(wp.to_torch(engine.owners).tolist(), [[-1, -1], [1, 1]])
        pos = engine._field("geom_pos")
        torch.testing.assert_close(pos, wp.to_torch(engine.d.geom_xpos))
        torch.testing.assert_close(pos[1, 3], torch.tensor([.4, .5, .025]))
        self.assertEqual(pos[1, 1, 2], -2.)
        half = engine._field("geom_size")[1, 3]
        torch.testing.assert_close(half, torch.tensor([.02, .025, .025]))
        torch.testing.assert_close(half, engine._field("geom_aabb")[1, 3, 1])
        torch.testing.assert_close(half.norm(), engine._field("geom_rbound")[1, 3])
