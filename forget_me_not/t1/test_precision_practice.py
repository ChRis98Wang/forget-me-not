"""Reset-only forefoot placement, field integrity and projection checks."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from . import precision_practice, precision_terrain as terrain, precision_walk as walk


def _batch(n, level):
    rng = torch.Generator().manual_seed(876)
    field = terrain.Field(n, "cpu", 42)
    ids = torch.arange(n)
    field.reset(ids, level)
    task = SimpleNamespace(goal_rng=rng, speed=.20)
    starts = torch.zeros(n, 21)
    yaw = (torch.rand(n, generator=rng)-.5)*.1745
    starts[:, 1] = (torch.rand(n, generator=rng)-.5)*.1
    starts[:, 3], starts[:, 6] = torch.cos(yaw/2), torch.sin(yaw/2)
    target = walk.goals(task, starts[:, :2], yaw, terrain.V3_LEVELS[level][1], level)[0]
    return field, ids, starts, target, level, torch.Generator().manual_seed(1987)


class PracticeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_preserves_density_other_parts_and_escape(self):
        for level in range(4):
            with self.subTest(level=level):
                args = _batch(128, level)
                field, ids, starts, goal, _, _ = args
                before, owners = field.maps.clone(), field.owners.clone()
                selected = precision_practice.arrange(*args)
                self.assertLessEqual(int(selected.sum()), len(ids)//2)
                self.assertGreater(int(selected.sum()), 32)
                torch.testing.assert_close(field.maps[~selected], before[~selected])
                torch.testing.assert_close(field.owners[~selected], owners[~selected])
                active, old = field.maps[..., 4] > 0., before[..., 4] > 0.
                added, removed = active & ~old, old & ~active
                self.assertTrue((added.sum((1, 2)) == 2*selected).all())
                self.assertTrue((removed.sum((1, 2)) == 2*selected).all())
                torch.testing.assert_close(field.maps[~(added|removed)], before[~(added|removed)])
                torch.testing.assert_close(field.owners[~added], owners[~added])
                # Exactly one complete owner moved with unchanged part sizes,
                # relative positions, heights and a new shared local owner id.
                cell = torch.arange(terrain.CELLS**2)[None, :, None]*terrain.PARTS
                key, prior = field.owners+cell, owners+cell
                for row in ids[selected]:
                    self.assertEqual(len(prior[row, old[row]].unique()), len(key[row, active[row]].unique()))
                    old_key = prior[row, removed[row]].unique()
                    new_key = key[row, added[row]].unique()
                    self.assertEqual((old_key.numel(), new_key.numel()), (1, 1))
                    self.assertEqual(int(((prior[row] == old_key) & old[row]).sum()), 2)
                    self.assertEqual(int(((key[row] == new_key) & active[row]).sum()), 2)
                moved, original = field.maps[added].reshape(-1, 2, 5), before[removed].reshape(-1, 2, 5)
                torch.testing.assert_close(moved[:, :, 2:], original[:, :, 2:])
                torch.testing.assert_close(moved[:, 0, :2]-moved[:, 1, :2],
                                           original[:, 0, :2]-original[:, 1, :2], atol=2.e-6, rtol=0.)
                self.assertTrue((moved[..., 4] <= .045).all())
                lo = (moved[..., :2]-moved[..., 2:4]).amin(1)
                hi = (moved[..., :2]+moved[..., 2:4]).amax(1)
                self.assertTrue(((lo/terrain.CELL).floor() == (hi/terrain.CELL).floor()).all())
                start = starts[selected, :2]
                yaw = 2.*torch.atan2(starts[selected, 6], starts[selected, 3])
                forward = torch.stack((yaw.cos(), yaw.sin()), -1)
                left = torch.stack((-yaw.sin(), yaw.cos()), -1)
                delta = (.5*(lo+hi) - start + terrain.PERIOD/2).remainder(terrain.PERIOD) - terrain.PERIOD/2
                path = goal[selected]-start
                length = path.norm(dim=-1)
                travel = path/length[:, None]
                along = (delta*travel).sum(-1)
                x, y = (delta*forward).sum(-1), (delta*left).sum(-1)
                self.assertTrue(((along >= .65) & (along <= .85) & (along < length)).all())
                self.assertTrue(((x >= .65) & (y.abs() < (x-.286)*1.30)).all())
                # Recover the candidate station independently. Either side must
                # have an unobstructed outboard 6 cm landing in the final map.
                step = (x-.18)/(forward*travel).sum(-1)
                track = .18*forward + step[:, None]*travel
                side = ((delta-track)*left).sum(-1)
                self.assertTrue(((side.abs() > .144) & (side.abs() < .153)).all())
                self.assertTrue((side < 0.).any() and (side > 0.).any())
                nominal = start + track + .16615*side.sign()[:, None]*left
                escape = nominal + .06*side.sign()[:, None]*left
                nearby = field.nearby(starts[:, :2])[selected]
                def clearance(point):
                    gap = (point[:, None]-nearby[..., :2]).abs()-nearby[..., 2:4]-.022
                    return gap.amax(-1).masked_fill(nearby[..., 4] <= 0., torch.inf).amin(-1)
                self.assertTrue((clearance(escape) >= .01).all())
                self.assertTrue((clearance(nominal) < .01).all())

    def test_partial_reset_and_refresh(self):
        field, _, starts, goal, level, rng = _batch(32, 0)
        ids = torch.arange(31, 0, -2)
        before, owners = field.maps.clone(), field.owners.clone()
        selected = precision_practice.arrange(field, ids, starts[ids], goal[ids], level, rng)
        self.assertTrue(selected.any())
        torch.testing.assert_close(field.maps[::2], before[::2])
        torch.testing.assert_close(field.owners[::2], owners[::2])
        # Refresh after approaching the target so the new cell enters the
        # moving 3x3 collision window. Both parts must share one cooldown.
        state = dict(layout=torch.zeros(32, terrain.SLOTS, 5),
                     toy_object=torch.zeros(32, terrain.SLOTS, dtype=torch.int32))
        pos = starts[ids, :2].numpy() + np.array([.45, 0.])
        field.refresh(state, ids.numpy(), pos, ids, reset=True)
        for row in ids[selected]:
            live = state["layout"][row, :, 4] > 0.
            moved = (state["toy_object"][row] % terrain.PARTS == 9) & live
            self.assertEqual(int(moved.sum()), 2)
            self.assertEqual(state["toy_object"][row, moved].unique().numel(), 1)

    def test_empty_infeasible_and_legacy_levels(self):
        for level in range(4, 10):
            args = _batch(4, level)
            field, _, _, _, _, rng = args
            before, owners, state = field.maps.clone(), field.owners.clone(), rng.get_state()
            self.assertFalse(precision_practice.arrange(*args).any())
            torch.testing.assert_close(field.maps, before)
            torch.testing.assert_close(field.owners, owners)
            torch.testing.assert_close(rng.get_state(), state)
        field, ids, starts, goal, level, rng = _batch(4, 0)
        self.assertEqual(precision_practice.arrange(field, ids[:0], starts[:0], goal[:0], level, rng).numel(), 0)
        before = field.maps.clone()
        self.assertFalse(precision_practice.arrange(field, ids, starts, -goal, level, rng).any())
        torch.testing.assert_close(field.maps, before)
        field.maps[..., 4] = -1.
        self.assertFalse(precision_practice.arrange(field, ids, starts, goal, level, rng).any())
        self.assertTrue((field.maps[..., 4] < 0.).all())
