"""V5 sensor-only foothold scoring and an optional static L4 diagnostic."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import torch

from . import spatial_tof
from .test_spatial_tof import _scene


def _scene_scores(count, seed):
    """Compare with the actual training footprints *after* scoring the sensor alone.

    Local plane, no motion or transport lag. Rows are correlated within a
    frame. These are candidate diagnostics, not outcomes of a walking trial.
    """
    from . import precision_heights, precision_probe, precision_terrain

    with patch.object(precision_heights, "heights", wraps=precision_heights.heights) as labels:
        depth, _ = precision_probe.l4_frames(count, seed=seed)
    _, scores = spatial_tof.foothold_grids(depth)
    xyz, yaw, maps = labels.call_args.args
    # Match the periodic copy closest to the robot at each exposure.
    field = precision_terrain.Field(count, "cpu", seed=seed)
    field.maps = maps
    layout = field.nearby(xyz[:, :2])
    return scores, xyz, yaw, layout


def _clearance(points, xyz, yaw, layout, channel):
    from . import precision_walk

    basis = torch.stack((yaw.cos(), yaw.sin(), -yaw.sin(), yaw.cos()), -1).reshape(-1, 2, 2)
    world = points @ basis + xyz[:, None, :2]
    if channel == 0:
        rx = ry = torch.full((len(xyz), 1), .022)
    else:
        c, s = yaw.cos().abs()[:, None], yaw.sin().abs()[:, None]
        rx, ry = .070*c + .015*s, .070*s + .015*c
    return torch.cat([precision_walk.clearance(world[part], layout[part], rx[part], ry[part])
                      for part in torch.arange(len(xyz)).split(16)])


def matched_l4(count=256, seed=20):
    """Independent clearance at the original 4 cm sensor-grid centers."""
    scores, xyz, yaw, layout = _scene_scores(count, seed)
    centers = torch.cartesian_prod(.58 + torch.arange(12)*.04, -.46 + torch.arange(24)*.04)
    result = {}
    for channel, name in enumerate(("front", "wheel")):
        score = scores[:, channel].flatten(1)
        enough = _clearance(centers, xyz, yaw, layout, channel) >= .01
        result[name] = dict(candidates=score.numel(), supported=int((score > 0).sum()),
                            safe_supported=int(((score > 0) & enough).sum()),
                            strong=int((score > .7).sum()),
                            safe_strong=int(((score > .7) & enough).sum()),
                            risk=int((~enough).sum()), detected=int(((score < 0) & ~enough).sum()))
    return result


def recall_l4(count=256, seed=20):
    """Single compressed view after translation, using actual 7x7 leg candidates.

    Move the virtual body .63 m for the front feet and .99 m for the wheels
    to query the same .81 m strip. No contact or physics rollout. Each nonzero
    error pools four fixed pose-tag offsets (+/-X or +/-Y), keeping the true
    locations unchanged. Score thresholds match foothold_memory.diagnostics.
    """
    from . import foothold_memory as fm

    scores, xyz, yaw, layout = _scene_scores(count, seed)
    bank = torch.zeros(count, 200, fm.WIDTH)
    bank[:, 0] = fm.encode(scores)
    geometry = fm.candidates("cpu")
    anchors, offsets, _ = geometry
    result = {}
    for channel, name in enumerate(("front", "wheel")):
        legs = slice(2*channel, 2*channel+2)
        travel = (.63, .99)[channel]
        points = (anchors[legs, None] + offsets).flatten(0, 1)
        points[:, 0] += travel
        safe = _clearance(points, xyz, yaw, layout, channel) >= .01
        reliability = torch.zeros(count, 200)
        reliability[:, 0] = (bank[:, 0, -1] > 0.) * 2.**(-(travel/.2*10)/160.)
        result[name] = {}
        for cm in (0, 2, 5):
            rows = []
            errors = ((0, 0),) if cm == 0 else ((cm, 0), (-cm, 0), (0, cm), (0, -cm))
            for ex, ey in errors:
                poses = torch.zeros(count, 3, 200)
                poses[:, 0, 0], poses[:, 1, 0] = -travel + ex*.01, ey*.01
                values = fm.read(bank, None, poses, reliability, geometry)
                rows.append(values.view(count, 4, 49)[:, legs].flatten(1))
            read = torch.stack(rows)
            valid, support = read.abs() > .05, read > .25
            risk = (~safe).expand_as(read)
            top, ix = fm.best(read.view(-1, count, 2, 49))
            chosen = safe.view(1, count, 2, 49).expand(len(rows), -1, -1, -1).gather(
                -1, ix[..., None]).squeeze(-1)
            proposals = top > .25
            result[name][cm] = dict(candidates=read.numel(), valid=int(valid.sum()),
                                    support=int(support.sum()), correct=int((support & safe).sum()),
                                    risks=int(risk.sum()), detected=int((risk & (read < -.20)).sum()),
                                    recommendations=int(proposals.sum()), hits=int((proposals & chosen).sum()))
    return result


class FootholdScores(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_one_projection_and_camera_contract(self):
        z = _scene(7.5, 0., box=(.82, .14, .05)).expand(3, 87, 42, 72).clone()
        z[1, 0] = float("nan")
        z.requires_grad_()
        with patch.object(spatial_tof, "_plane", wraps=spatial_tof._plane) as plane:
            relief, signed = spatial_tof.foothold_grids(z)
        self.assertEqual(plane.call_count, 2)  # one fit per chunk, shared by both grids
        self.assertEqual(signed.shape, (3, 87, 2, 12, 24))
        self.assertEqual(signed.dtype, torch.float32)
        self.assertFalse(signed.requires_grad or relief.requires_grad)
        self.assertFalse(signed[1, 0].any())
        self.assertTrue((signed.abs() <= 1.).all())
        torch.testing.assert_close(relief, spatial_tof.relief_grid(z), rtol=0., atol=0.)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            _, flat = spatial_tof.foothold_grids(z.flatten(-2))
        torch.testing.assert_close(flat, signed, atol=0., rtol=0.)
        empty = spatial_tof.foothold_grids(z[:0])
        self.assertEqual([v.shape for v in empty], [(0, 87, 27), (0, 87, 2, 12, 24)])
        with self.assertRaises(ValueError):
            spatial_tof.foothold_grids(torch.zeros(190, 288))

    def test_unknown_and_missing_center_never_score_as_safe(self):
        frames = torch.stack([torch.full((42, 72), v) for v in
                              (float("nan"), float("inf"), 0., -.2, .11, .8, 6.)])
        _, scores = spatial_tof.foothold_grids(frames)
        self.assertFalse(scores.any())
        frame = _scene(7.5, 0.)
        _, clear = spatial_tof.foothold_grids(frame)
        self.assertTrue((clear >= 0.).all())
        self.assertTrue((clear[:, 4, 12] > .8).all())
        # A band without any transmitted depth has no candidate support.
        frame[:, 32:40] = 6.
        _, masked = spatial_tof.foothold_grids(frame)
        self.assertFalse(masked[:, 4, 12].any())
        self.assertTrue((masked[:, 4, 19] > .8).all())

    def test_toy_position_and_footprint(self):
        image = _scene(7.5, 0., box=(.82, .14, .05))
        _, score = spatial_tof.foothold_grids(image)
        self.assertTrue((score[:, 6, 15] < -.8).all())
        self.assertTrue((score[:, 6, 8] > .5).all())
        # 12 cm behind the target, only the longer wheel touches the toy margin.
        self.assertGreater(score[0, 3, 15], 0.)
        self.assertLess(score[0, 3, 15], score[0, 3, 8])
        self.assertLess(score[1, 3, 15], 0.)
        _, moved = spatial_tof.foothold_grids(image, mount_xy=(.326, -.04))
        torch.testing.assert_close(moved[:, 1:, :-1], score[:, :-1, 1:], atol=1.e-5, rtol=0.)

    def test_raster_margin_wheel_support_and_weak_returns(self):
        # Exact center targets isolate raster and footprint rules from plane fit.
        points = torch.cartesian_prod(.58+torch.arange(12)*.04, -.46+torch.arange(24)*.04)
        x, y = points.T
        h = torch.zeros(3, len(x))
        valid = torch.ones_like(h, dtype=torch.bool)
        valid[0, 7*24+12] = valid[0, 8*24+12] = False
        h[1:, 6*24+12] = torch.tensor([.014, .045])
        score = spatial_tof._footholds(x.expand_as(h), y.expand_as(h), h, valid)
        self.assertEqual(score[0, 1, 6, 12], 0.)
        self.assertGreater(score[0, 0, 6, 12], 0.)
        self.assertLess(score[1, 0, 6, 12], 0.)
        self.assertLess(score[2, 0, 6, 12], score[1, 0, 6, 12])
        self.assertEqual((score[2, 0] < 0).sum(), 9)
        self.assertEqual((score[2, 1] < 0).sum(), 15)

    @unittest.skipUnless(find_spec("warp"), "Optional Warp CPU renderer unavailable")
    def test_enhanced_v25_candidate_precision_and_coverage(self):
        for row in matched_l4(64).values():
            self.assertGreater(row["supported"], .35*row["candidates"])
            self.assertGreater(row["safe_supported"], .95*row["supported"])
            self.assertGreater(row["strong"], .20*row["candidates"])
            self.assertGreater(row["safe_strong"], .98*row["strong"])
            self.assertGreater(row["detected"], .80*row["risk"])

    @unittest.skipUnless(find_spec("warp"), "Optional Warp CPU renderer unavailable")
    def test_compressed_readback_after_virtual_travel(self):
        for rows in recall_l4(64).values():
            self.assertEqual(rows[0]["candidates"], 64*2*49)
            for cm in (0, 2, 5):
                row = rows[cm]
                # The same ground-truth footprint risks are queried four
                # times for each error radius. Only the memory tag moves.
                self.assertEqual(row["risks"], rows[0]["risks"]*(4 if cm else 1))
                self.assertGreater(row["valid"], .7*row["candidates"])
                self.assertGreater(row["support"], .4*row["candidates"])
                if cm <= 2:
                    self.assertGreater(row["correct"], .93*row["support"])
                    self.assertGreater(row["detected"], .8*row["risks"])
