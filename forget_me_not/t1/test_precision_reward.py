"""Paired single-step checks of omnidirectional walking reward versions."""
import unittest

import torch

from . import gait, lab_task, precision_walk as walk
from .env import T1Env
from .test_lab_task import data_from


class PrecisionReward(unittest.TestCase):
    def setUp(self):
        self.env = T1Env()
        self.env.reset()
        self.cfg = dict(terrain="toys", command_mode="waypoint", precision_walk=True)
        self.task = lab_task.Task(self.env.model, self.cfg, "cpu")
        self.legacy = lab_task.Task(self.env.model, dict(self.cfg, walk_reward_v2=False), "cpu")
        for task in (self.task, self.legacy):
            walk.init(task, "cpu", 42)

    def sample(self, task, *, velocity=0., target=.2, new=True, swing_z=None, high_part=False,
               planned_stance=False, loaded=False, peak=0., arrive=False):
        """Exact heading/support in a level synthetic pose, optionally above a toy."""
        data = data_from([self.env])
        data.xmat[:, task.base] = torch.eye(3).flatten()
        data.qpos[:, 2] = .37
        data.qvel.zero_()
        data.qvel[:, 0] = velocity
        xy = data.qpos[:, :2]
        before = xy - torch.tensor([[gait.DT*velocity, 0.]])
        z, action = torch.zeros(1), torch.zeros(1, 12)
        stance = torch.ones(1, 4, dtype=torch.bool)
        contacts = stance.clone()
        data.site_xpos[:, task.sites, :2] = task.anchors
        data.site_xpos[:, task.sites, 2] = task.radii
        layout = torch.tensor([[[.18, .16615, .025, .020, -1.], [.22, .16615, .013, .02, -1.]]])
        if swing_z is not None:
            data.site_xpos[:, task.sites[0], 2] += swing_z
            contacts[:, 0], stance[:, 0] = loaded, planned_stance
            layout[:, 0, 4] = .04
            if high_part:
                layout[:, 1, 4] = .07
        distance = .14 if arrive else 1.
        state = dict(layout=layout, walk_cmd=torch.tensor([[target, 0., 0.]]),
                     wp_command=torch.tensor([[distance, 0., 0., 1., 6.]]),
                     goal=xy+torch.tensor([[distance, 0.]]), goal_yaw=z, steps=z.int(),
                     cap=z+.35, walk_level=z+4, air=torch.tensor([[2, 0]]),
                     touched=torch.zeros(1, 2, dtype=torch.bool),
                     toy_touch=torch.tensor([[peak > .5, False, False, False]]),
                     rear_active=torch.zeros(1, 2, dtype=torch.bool), dirty=z.bool(),
                     peak=z+peak, events=z.int(), total=z.int(), worst=z, prev=action,
                     since_landing=torch.zeros(1, 2), clean_distance=z, initial_blind=z.bool(),
                     best=z+distance+(max(0., gait.DT*velocity) if new else -.05),
                     length=z+1.5, remaining=z+6.)
        return walk.finish(task, data, state, action, z, z, stance, torch.zeros(1, 4),
                           contacts, before, 4)[1]

    def test_standing_and_retracing_do_not_pay_like_advancing(self):
        legacy = self.sample(self.legacy)
        idle = self.sample(self.task)
        self.assertAlmostEqual(legacy["reward"].item(), .1 + .95*torch.exp(torch.tensor(-(.2/.23)**2)).item(), 5)
        self.assertAlmostEqual(idle["reward"].item(), -.05, 5)
        # A round trip entirely behind the best point cannot farm progress.
        retreat = self.sample(self.task, velocity=-.2, new=False)
        recover = self.sample(self.task, velocity=.2, new=False)
        self.assertLess((retreat["reward"] + recover["reward"]).item(), 0.)
        self.assertGreater(recover["reward"], retreat["reward"])
        # A genuine advance at cruise and a reversal around zero keep V1 scores.
        for sample in (dict(velocity=.2), dict(target=.03)):
            a, b = (self.sample(t, **sample) for t in (self.task, self.legacy))
            torch.testing.assert_close(a["reward"], b["reward"])

    def test_vertical_relief_is_local_to_unloaded_swing(self):
        for height, cost in ((.04, .28), (.046, .14), (.052, 0.), (.075, 0.)):
            legacy, current = (self.sample(t, swing_z=height) for t in (self.legacy, self.task))
            self.assertAlmostEqual(legacy["toy_near_cost"].item(), .28, 5)
            self.assertAlmostEqual(current["toy_near_cost"].item(), cost, 5)
            self.assertGreater(current["toy_lookahead_cost"], 0.)
            torch.testing.assert_close(current["toy_lookahead_cost"], legacy["toy_lookahead_cost"])
        # A neighbouring tall piece still matters after clearing the low one.
        self.assertGreater(self.sample(self.task, swing_z=.06, high_part=True)["toy_near_cost"], 0.)
        for case in (dict(planned_stance=True), dict(loaded=True)):
            m = self.sample(self.task, swing_z=.06, **case)
            self.assertAlmostEqual(m["toy_near_cost"].item(), .28, 5)
            if case.get("loaded"):
                self.assertEqual(m["front_unsafe"].item(), 1)

    def test_substep_collision_survives_a_high_swing_and_waypoint_switch(self):
        # A collision earlier in the tick disqualifies even a now-clear swing.
        for task in (self.legacy, self.task):
            clean = self.sample(task, swing_z=.07, arrive=True, peak=.5)
            hit = self.sample(task, swing_z=.07, arrive=True, peak=.51)
            self.assertTrue(clean["success"] and hit["arrived"] and hit["waypoint_switch"])
            self.assertFalse(hit["success"] or hit["done"])
            self.assertAlmostEqual(hit["toy_near_cost"].item(), .28, 5)
            self.assertGreater(hit["toy_contact_cost"], 0.)
            self.assertEqual(hit["toy_clean_gate"].item(), 0.)
