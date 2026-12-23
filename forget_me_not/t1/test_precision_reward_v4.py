"""Counterfactual tests for V4 local rewards and strict clean segments."""
from types import SimpleNamespace
import unittest

import torch

from . import precision_reward_v4 as v4, precision_walk as walk


def _inputs(n):
    z = torch.zeros(n)
    feet = torch.full((n, 4), .06)
    return dict(s=dict(clean_distance=z.clone()), sep=feet, ahead=feet.clone(), nominal_gap=feet.clone(),
                safe=torch.zeros(n, 2, dtype=torch.bool), landed=torch.zeros(n, 2, dtype=torch.bool),
                travel=torch.full((n, 2), .04), contacts=torch.ones(n, 4, dtype=torch.bool),
                novel=z+1., target=z+.2, actual_speed=z+.2, first=z.bool(), collision=z.bool(),
                dirty=z.bool(), progress=z+.004, movement=z+1.5, tracking=z+1., clean=z+.55)


class LocalCorrections(unittest.TestCase):
    def test_only_improved_safe_landings_and_supported_wheels(self):
        data = _inputs(10)
        data["nominal_gap"][:4, 0] = -.03
        data["landed"][:5, 0] = True
        data["safe"][[0, 1, 3, 4], 0] = True
        data["sep"][1, 0] = .010
        data["collision"][3] = True
        # Wheel cases: supported, unweighted, approaching a hazard,
        # no record progress, and insufficient current gap.
        data["nominal_gap"][5:, 2] = -.03
        data["contacts"][6, 2] = False
        data["ahead"][7, 2] = .009
        data["novel"][8] = 0.
        data["sep"][9, 2] = .009
        bonus = v4.corrections(**data)[3]
        torch.testing.assert_close(bonus, torch.tensor([.75, .75, 0., 0., 0., .15, 0., 0., 0., 0.]))

    def test_hazard_rush_and_short_touchdown(self):
        data = _inputs(6)
        data["actual_speed"][:] = .36
        data["ahead"][1:4, 3] = -.02
        data["actual_speed"][2] = .23
        data["actual_speed"][3] = .29
        data["travel"][:] = .01
        data["landed"][1:3, 0] = True
        data["landed"][3:] = True
        data["target"][4] = .12
        data["travel"][2, 0] = .0125
        data["travel"][5] = .04
        rush, tiny = v4.corrections(**data)[4:6]
        torch.testing.assert_close(rush, torch.tensor([0., .55, 0., .1375, 0., 0.]))
        torch.testing.assert_close(tiny, torch.tensor([0., .35, 0., .70, 0., 0.]))

    def test_recovery_uses_new_distance_and_first_hit_only_once(self):
        data = _inputs(6)
        data["dirty"][1:] = True
        data["collision"][1:3] = True
        data["first"][1] = True
        data["s"]["clean_distance"][:] = torch.tensor([0., .1, 0., .026, .056, .12])
        data["nominal_gap"][:, 2] = -.03
        movement, track, clean, bonus, _, _, extra = v4.corrections(**data)
        retained = torch.tensor([1., 0., 0., .5, 1., 1.])
        torch.testing.assert_close(clean, .55*retained)
        torch.testing.assert_close(movement, .95+.55*retained)
        torch.testing.assert_close(track, .65+.35*retained)
        torch.testing.assert_close(bonus, .15*retained)
        torch.testing.assert_close(extra, torch.tensor([0., 2.5, 0., 0., 0., 0.]))
        data["progress"].zero_()
        data["s"]["clean_distance"].zero_()
        self.assertFalse(v4.corrections(**data)[2][1:].any())

    def test_finish_rotated_footprints_and_contacts(self):
        # Rotating every lane by +90 degrees catches a body/world coordinate
        # mix-up. Lane 0 corrects a dangerous IK landing, 1 shuffles, 2 rolls
        # clear and 3 brushes with the wheel. Lane 4 rushes laterally near a toy.
        n = 9
        task = SimpleNamespace(base=0, sites=[0, 1, 2, 3], speed=.2, walk_reward_v2=False,
                               walk_reward_v3=True, walk_reward_v4=True,
                               radii=torch.tensor([.022, .022, .07, .07]))
        walk.init(task, "cpu", 42)
        task.return_rng = torch.Generator().manual_seed(100)
        z = torch.zeros(n)
        support = torch.ones(n, 4, dtype=torch.bool)
        action = torch.zeros(n, 12)
        rotation = torch.tensor([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        pos = torch.tensor([.6, -.4]).expand(n, 2)
        ik = task.anchors.expand(n, 4, 2)
        foot = pos[:, None] + ik @ rotation[:2, :2].T
        sites = torch.cat((foot, task.radii.view(1, 4, 1).expand(n, 4, 1)), -1)
        sites[:2, 0, 0] -= .06
        sites[2, 2, 0] -= .06
        data = SimpleNamespace(qpos=torch.cat((pos, (z+.37)[:, None]), 1), qvel=torch.zeros(n, 6),
                               xmat=rotation.flatten().expand(n, 1, 9), site_xpos=sites)
        data.qvel[:, 1] = .20
        data.qvel[4, 0] = .35
        layout = torch.zeros(n, 1, 5)
        layout[:5, 0, :2] = foot[:5, 0]
        layout[2:4, 0, :2] = foot[2:4, 2]
        layout[4, 0, 0] += .047
        layout[:5, 0, 2:] = torch.tensor([.02, .02, .04])
        air = torch.zeros(n, 2, dtype=torch.int32)
        air[:2, 0] = 2
        since = torch.full((n, 2), .04)
        since[1, 0] = 0.
        distance = z+1.
        distance[5:8] = .14
        goal = pos + torch.stack((z, distance), 1)
        touch = torch.zeros_like(support)
        touch[3, 2] = True
        touch[5, [0, 2]] = True
        touch[8, 2] = True
        body = z.bool()
        body[5] = True
        dirty = z.bool()
        dirty[[6, 8]] = True
        hit = touch.any(-1)
        state = dict(layout=layout, steps=z.int(), walk_cmd=torch.stack((z+.2, z, z), 1),
                     wp_command=torch.stack((distance, z, z, z+1, z+7), 1), goal=goal, goal_yaw=z,
                     cap=z+.35, walk_level=z.int()+4, length=z+1.5, best=distance+.004,
                     remaining=z+7, initial_blind=z.bool(), air=air, ik_xy=ik,
                     toy_touch=touch, toy_body_touch=body, touched=torch.zeros(n, 2, dtype=torch.bool),
                     rear_active=torch.zeros(n, 2, dtype=torch.bool), dirty=dirty,
                     peak=hit.float()*40., events=(hit & ~dirty).int(), total=z.int(), worst=z,
                     prev=action, clean_distance=z, since_landing=since, prev_soles=torch.zeros_like(sites),
                     adjust_ticks=z, uwb_age_ms=z, uwb_error_mm=z, leg_origin=pos.clone(),
                     practice_leg=z.bool(), return_leg=z.bool())
        state["practice_leg"][5:7] = True
        state["return_leg"][7] = True

        def evaluate(enabled):
            task.walk_reward_v4 = enabled
            return walk.finish(task, data, state, action, z, z, support, torch.zeros(n, 4),
                               support, pos-torch.tensor([0., .004]), 4)[:2]

        _, prior = evaluate(False)
        new, m = evaluate(True)
        self.assertEqual((m["toy_adjustment"] > 0.).nonzero().flatten().tolist(), [0, 2])
        self.assertEqual((m["toy_shuffle_cost"] > 0.).nonzero().flatten().tolist(), [1])
        self.assertEqual((m["toy_rush_cost"] > 0.).nonzero().flatten().tolist(), [4])
        self.assertGreater(m["reward"][0], prior["reward"][0])
        self.assertGreater(m["reward"][2], prior["reward"][2])
        self.assertLess(m["reward"][1], prior["reward"][1])
        self.assertLess(m["reward"][4], prior["reward"][4])
        self.assertTrue((m["reward"][hit] < 0.).all())
        self.assertEqual(m["first_rear"].nonzero().flatten().tolist(), [3, 5])
        self.assertTrue(m["first_front"][5] and m["first_body"][5])
        self.assertEqual(m["rear_hits"].nonzero().flatten().tolist(), [3, 5, 8])
        torch.testing.assert_close(m["toy_contact_cost"]-prior["toy_contact_cost"],
                                   2.5*torch.tensor([0., 0., 0., 1., 0., 1., 0., 0., 0.]))
        self.assertEqual(m["gate_reward"][5:8].tolist(), [0., 0., 1.5])
        self.assertEqual(m["toy_clean_gate"][5:8].tolist(), [0., 0., 6.])
        self.assertEqual(m["success"].nonzero().flatten().tolist(), [7])
        self.assertEqual(m["practice_segments"].nonzero().flatten().tolist(), [5, 6])
        self.assertFalse(m["practice_wins"].any())
        self.assertEqual(m["return_wins"].nonzero().flatten().tolist(), [7])
        self.assertFalse(new["practice_leg"].any() or new["return_leg"].any())
        self.assertFalse(new["dirty"][5:8].any())
        self.assertTrue(new["dirty"][3] and new["dirty"][8])
