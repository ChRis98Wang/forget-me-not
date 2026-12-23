"""Counterfactual checks for the V3 safety / motion trade-off on CPU."""
import unittest
from types import SimpleNamespace

import torch

from . import gait, precision_reward_v3 as reward, precision_walk as walk


class SafetyShaping(unittest.TestCase):
    def evaluate(self, state, novel, ratio, *, gap=.06, tracking=1., foot=0.):
        z = torch.zeros_like(state["peak"])
        clearance = z[:, None].expand(-1, 4).clone() + .06
        clearance[:, 0] = gap
        collision = (state["peak"] > .5) | (state["events"] > 0)
        movement, track, landing, look, impact, clean = reward.shape(
            state, target=z+.20, ratio=z+ratio, novel=z+novel, tracking=z+tracking,
            foot_reward=z+foot, sep=clearance, ahead=clearance, collision=collision,
            first=collision & False, unsafe=torch.zeros(len(z), 2, dtype=torch.bool), rear_hits=z)
        near = .28 * ((.022 - clearance) / .04).clamp(0, 1).sum(-1)
        # Upper bound with perfect heading, support and no stability costs.
        score = movement + .95 * track + landing + .80 - near - look - impact
        return score, clean

    def test_even_sustained_contact_cannot_pay_for_advancing(self):
        state = dict(peak=torch.tensor([0., .51, 40., 100., 2500., 0.]),
                     events=torch.tensor([0, 0, 0, 0, 0, 1]), adjust_ticks=torch.zeros(6))
        fast, bonus = self.evaluate(state, 1., 1.)
        slow, _ = self.evaluate(state, .5, .5, tracking=.82)
        touchdown, _ = self.evaluate(state, 1., 1., foot=2.)
        self.assertAlmostEqual(fast[0].item(), 3.25, places=5)
        self.assertGreater(slow[0], 0.)
        self.assertTrue((fast[1:] < 0.).all())
        self.assertAlmostEqual(bonus[0].item(), .55, places=5)
        self.assertTrue((bonus[1:] == 0.).all())
        torch.testing.assert_close(touchdown[1:], fast[1:])
        self.assertAlmostEqual((touchdown - fast)[0].item(), 3., places=5)
        # Once clear, even a previously dirty lane should recover.
        state["peak"].zero_()
        state["events"].zero_()
        recovered, _ = self.evaluate(state, 1., 1.)
        torch.testing.assert_close(recovered, fast[0].expand_as(fast))

    def test_allowance_expires_and_retracing_never_refills_it(self):
        state = dict(peak=torch.zeros(1), events=torch.zeros(1), adjust_ticks=torch.zeros(1))
        first, _ = self.evaluate(state, 0., 0., gap=-.01, tracking=.45)
        for _ in range(int(reward.ADJUST_TICKS)-1):
            self.evaluate(state, 0., 0., gap=-.01, tracking=.45)
        self.assertEqual(state["adjust_ticks"].item(), reward.ADJUST_TICKS)
        stalled, _ = self.evaluate(state, 0., 0., gap=-.01, tracking=.45)
        self.assertGreater(first, stalled)
        self.assertLess(stalled, 0.)
        retreat, _ = self.evaluate(state, 0., -1.)
        recovery, credit = self.evaluate(state, 0., 1.)
        self.assertLess(retreat + recovery, 0.)
        self.assertEqual(credit.item(), 0.)
        self.assertEqual(state["adjust_ticks"].item(), reward.ADJUST_TICKS)
        self.evaluate(state, 1., 1.)
        self.assertLess(state["adjust_ticks"].item(), reward.ADJUST_TICKS)

    def test_sweep_catches_midpoint_even_when_base_is_still(self):
        # Rear wheel moves laterally by 2 cm per step, so the projected sweep
        # covers 9 cm. The start and end clear a narrow 1 cm wide obstacle.
        z = torch.zeros(2, 4)
        soles = torch.zeros(2, 4, 3)
        soles[:, 2, 0] = 1.
        prev = soles.clone()
        prev[:, 2, 1] = -.02
        state = dict(prev_soles=prev, steps=torch.tensor([10, 0]),
                     layout=torch.tensor([[[1., .045, .03, .005, .04]]]).expand(2, -1, -1))
        current, ahead = reward.preview(state, soles, z, torch.zeros(2, 6), z+.07, z+.015,
                                        z.bool(), z.bool(), z.bool())
        self.assertGreater(current[0, 2], .02)
        self.assertLess(ahead[0, 2], 0.)
        # The reset lane must ignore a pre-reset footprint.
        torch.testing.assert_close(current[1], ahead[1])
        torch.testing.assert_close(state["prev_soles"], soles)
        self.assertEqual(state["prev_soles"].shape, (2, 4, 3))

    def test_descending_foot_and_loaded_foot_keep_their_risk(self):
        z = torch.zeros(3, 4)
        soles = torch.zeros(3, 4, 3)
        soles[:, 0, 2] = .098
        prev = soles.clone()
        prev[1, 0, 2] += .016
        state = dict(prev_soles=prev, steps=torch.ones(3),
                     layout=torch.tensor([[[0., 0., .03, .03, .04]]]).expand(3, -1, -1))
        contacts = z.bool()
        contacts[2, 0] = True
        now, ahead = reward.preview(state, soles, soles[..., 2]-.022, torch.zeros(3, 6),
                                    z+.022, z+.022, z.bool(), contacts, z.bool())
        self.assertGreater(ahead[0, 0], .022)
        self.assertGreater(now[1, 0], .022)
        self.assertLess(ahead[1, 0], 0.)
        self.assertLess(now[2, 0], 0.)

    def test_full_reward_paired_contact_and_gate(self):
        # Cruise, half speed, sustained front rub, first front hit, body hit
        # upon arrival, dirty arrival, clean arrival, and first wheel hit.
        n = 8
        task = SimpleNamespace(base=0, sites=[0, 1, 2, 3], speed=.2, walk_reward_v2=True,
                               radii=torch.tensor([.022, .022, .07, .07]))
        walk.init(task, "cpu", 42)
        z = torch.zeros(n)
        action = torch.zeros(n, 12)
        support = torch.ones(n, 4, dtype=torch.bool)
        data = SimpleNamespace(qpos=torch.stack((z, z, z+.37), 1), qvel=torch.zeros(n, 6),
                               xmat=torch.eye(3).flatten().expand(n, 1, 9),
                               site_xpos=torch.cat((task.anchors, task.radii[:, None]), 1).expand(n, 4, 3))
        data.qvel[:, 0] = .2
        data.qvel[1, 0] = .1
        delta = data.qvel[:, :2] * gait.DT
        distance = z+1.
        distance[4:7] = .14
        goal = torch.stack((distance, z), 1)
        layout = torch.tensor([.18, .21715, .032, .030, -1.]).repeat(n, 1, 1)
        layout[2:4, 0, 4] = .04
        dirty, body, touch = z.bool(), z.bool(), torch.zeros_like(support)
        dirty[[2, 5]], body[4], touch[2:4, 0], touch[7, 2] = True, True, True, True
        hit = touch.any(-1) | body
        state = dict(layout=layout, steps=z.int(), walk_cmd=torch.stack((z+.2, z, z), 1),
                     wp_command=torch.stack((distance, z, z, z+1, z+7), 1), goal=goal, goal_yaw=z,
                     cap=z+.35, walk_level=z.int()+4, length=z+1.5, best=distance+delta[:, 0],
                     remaining=z+7, initial_blind=z.bool(), air=torch.zeros(n, 2, dtype=torch.int32),
                     toy_touch=touch, toy_body_touch=body, touched=touch[:, :2], rear_active=touch[:, :2],
                     dirty=dirty, peak=hit.float()*40., events=(hit & ~dirty).int(), total=z.int(),
                     worst=z, prev=action, clean_distance=z, since_landing=torch.zeros(n, 2),
                     prev_soles=torch.zeros(n, 4, 3), adjust_ticks=z, uwb_age_ms=z, uwb_error_mm=z)

        def run(v3):
            task.walk_reward_v3 = v3
            return walk.finish(task, data, state, action, z, z, support, torch.zeros(n, 4),
                               support, -delta, 4)[1]

        old, new = run(False), run(True)
        self.assertAlmostEqual(old["reward"][2].item(), 2.529, places=4)
        self.assertAlmostEqual(new["reward"][2].item(), -1.046, places=4)
        self.assertGreater(new["reward"][1], new["reward"][2])
        self.assertLess(new["reward"][3], new["reward"][2])
        torch.testing.assert_close(old["reward"][:2], new["reward"][:2])
        self.assertTrue((new["reward"][hit] < 0.).all())
        self.assertTrue((new["toy_clean_progress"][hit] == 0.).all())
        self.assertEqual(new["gate_reward"][4:7].tolist(), [0., 1.5, 1.5])
        self.assertEqual(new["toy_clean_gate"][4:7].tolist(), [0., 0., 6.])
        for key, row in (("first_front", 3), ("first_body", 4), ("first_rear", 7), ("success", 6)):
            self.assertEqual(new[key].nonzero().flatten().tolist(), [row])
