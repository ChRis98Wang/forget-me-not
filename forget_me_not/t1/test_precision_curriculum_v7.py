"""Regressions for V7 UWB retraces, natural practice and wheel sweep rewards."""
from importlib.util import find_spec
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import precision_memory_legs as legs, precision_practice, precision_reward_v7 as reward
from . import precision_walk as walk


class ReturnCurriculum(unittest.TestCase):
    def test_spaced_delivered_fixes_heading_and_deadline(self):
        n = 1024
        z = torch.zeros(n)
        start = torch.tensor([.03, -.02]).repeat(n, 1)
        sampled = (start + 2., z.clone(), z + 2., z + 12., z.bool())
        for level, path in enumerate(((.4, .82, 1.05), (.52, 1.08, 1.3), (.72, 1.48, 1.72),
                                      (.8, 1.6, 2.), (1., 2., 3.))):
            with self.subTest(level=level):
                rng = torch.Generator().manual_seed(33)
                s = dict(leg_origin=start, trail_tip=start, uwb_heading=z + math.pi/2,
                         return_leg=z.bool(), initial_blind=z.bool())
                for distance in path:
                    s["uwb_xy"] = start + torch.tensor([0., distance])
                    pos = s["uwb_xy"] + torch.tensor([.01, .035])
                    hit = torch.full((n,), distance == path[-1])
                    goal, angle, length, seconds, blind, active = legs.choose_v7(
                        level, s, hit, pos, sampled, .2, rng)
                    if not hit.any():
                        self.assertFalse(active.any())
                self.assertAlmostEqual(active.float().mean().item(), legs.V7_RETURN_PROBABILITY[level], delta=.05)
                previous = path[0] if level < 3 else 0.
                torch.testing.assert_close(goal[active], start[active] + torch.tensor([0., previous]))
                torch.testing.assert_close(angle[active], s["uwb_heading"][active])
                torch.testing.assert_close(length[active], (pos - goal).norm(dim=-1)[active])
                torch.testing.assert_close(seconds[active], z[active] + 2.5 + (distance-previous)/.2)
                torch.testing.assert_close(blind, active)
                for new, old in zip((goal, angle, length, seconds, blind), sampled):
                    torch.testing.assert_close(new[~active], old[~active])

    def test_eligibility_excludes_repeated_blind_short_and_sideways_returns(self):
        z = torch.zeros(7)
        fix = torch.stack((z+.5, z), -1)
        fix[3] = torch.tensor([.04, .6])
        fix[4, 0] = .25
        pos = fix.clone()
        pos[5, 0] = .2
        s = dict(leg_origin=torch.zeros_like(fix), trail_tip=fix.clone(), uwb_heading=z,
                 uwb_xy=fix, return_leg=z.bool(), initial_blind=z.bool())
        clean = torch.ones_like(z, dtype=torch.bool)
        clean[0] = False
        s["return_leg"][1] = True
        s["initial_blind"][2] = True
        with patch.dict(legs.V7_RETURN_PROBABILITY, {0: 1.}):
            result = legs.choose_v7(0, s, clean, pos, (pos+1., z, z+1., z+7., z.bool()),
                                    .2, torch.Generator().manual_seed(1))
        self.assertEqual(result[-1].nonzero().flatten().tolist(), [6])

    def test_natural_practice_keeps_the_map_and_excludes_ineligible_lanes(self):
        task = SimpleNamespace(practice_rng=torch.Generator().manual_seed(42), speed=.2)
        walk.init(task, "cpu", 4)
        n = 18
        pos = torch.zeros(n, 2)
        yaw = torch.full((n,), math.pi/2)
        boxes = torch.tensor([[[-.16615, .72, .01, .02, .04]]]).repeat(n, 1, 1)
        boxes[3, :, 4] = .08  # too tall
        boxes[6, :, 2] = .08  # blocks both lateral corrections
        boxes[9, :, 1] = .47  # outside the practice range
        saved = boxes.clone()
        eligible = torch.ones(n, dtype=torch.bool)
        eligible[12] = False
        goal = torch.ones(n, 2)
        sampled = (goal, torch.zeros_like(yaw), torch.ones(n), torch.full((n,), 7.), ~eligible)
        used = precision_practice.select_path(task, dict(layout=boxes), 0, eligible, pos, yaw, sampled)
        self.assertEqual(used.nonzero().flatten().tolist(), [0, 15])
        torch.testing.assert_close(goal[used], torch.tensor([[0., 1.], [0., 1.]]))
        torch.testing.assert_close(goal[~used], torch.ones_like(goal[~used]))
        torch.testing.assert_close(sampled[1][used], yaw[used])
        torch.testing.assert_close(boxes, saved)

    def test_real_wheel_track_must_stay_clear_and_advance(self):
        # Endpoints both clear the prism. Only the interpolated nominal
        # track crosses it unless the actual wheel repeats the same sweep.
        n = 8
        z = torch.zeros(n)
        s = dict(goal=torch.zeros(n, 2), leg_origin=torch.zeros(n, 2), steps=z.int(),
                 layout=torch.tensor([[[0., 0., .01, .005, .04]]]).repeat(n, 1, 1))
        s["layout"][5, 0, 4] = -1.
        reward.reset(s, torch.arange(n))
        wheels = torch.ones(n, 4, 2)
        wheels[:, 2] = torch.tensor([0., .08])
        reference = wheels.clone()
        rx, ry = torch.full((n, 4), .070), torch.full((n, 4), .015)
        support = torch.ones(n, 4, dtype=torch.bool)
        stance = support.clone()
        stance[6, 2] = False
        for tick in range(reward.SWEEP_TICKS+1):
            s["steps"].fill_(tick)
            reference[:, 2, 1] = -.04 if tick < 5 else .04
            wheels[4, 2, 1] = reference[4, 2, 1]
            collision = z.bool()
            collision[3] = tick == 5
            if tick == 8:
                reward.reset(s, torch.tensor([7]))
            advance = z + 1.
            advance[1] = 0.
            support[2, 2] = False
            bonus = reward.wheel_bonus(s, wheels, reference, rx, ry, stance, support, collision, advance)
            if tick < reward.SWEEP_TICKS:
                self.assertFalse(bonus.any())
        torch.testing.assert_close(bonus, torch.tensor([.12, 0., 0., 0., 0., 0., 0., 0.]))

    @unittest.skipUnless(find_spec("warp"), "optional Warp runtime missing")
    def test_switch_attribution_and_physical_reset(self):
        from . import runner
        from .curriculum import EpisodeTracker
        from .test_precision_integration import _solver
        args = runner.parser(True).parse_args(["--device", "cpu", "--precision-walk-v7", "--fresh",
                                               "--num-envs", "4", "--profile", "small"])
        _, _, cfg, course = runner.configure(args, {}, True)
        tracker = EpisodeTracker(4, cfg, course)
        with _solver() as lab, patch.dict(legs.V7_RETURN_PROBABILITY, {0: 1.}):
            env = lab(4, cfg, 42, torch.device("cpu"), graph=False)
            self.addCleanup(env.close)
            env.reset()
            s = env.state
            origin = s["uwb_xy"] - torch.tensor([.52, 0.])
            s["leg_origin"][:] = s["trail_tip"][:] = origin
            s["goal"][:3] = env.physics.qpos[:3, :2]
            s["return_leg"][1:] = True
            s["dirty"][1] = True
            s["remaining"][3] = .001
            obs, m, done, _, _ = env.step_torch(torch.zeros(4, 12), tracker)
            self.assertEqual(obs["command"].shape, (4, 5))
            self.assertLess(obs["command"][0, 0], -.25)
            torch.testing.assert_close(env.state["goal"][0], origin[0])
            self.assertEqual(done.tolist(), [False, False, False, True])
            self.assertEqual(m["return_steps"].tolist(), [False, True, True, True])
            self.assertEqual(m["return_dirty_arrivals"].nonzero().flatten().tolist(), [1])
            self.assertEqual(m["return_wins"].nonzero().flatten().tolist(), [2])
            self.assertEqual(m["return_timeouts"].nonzero().flatten().tolist(), [3])
            self.assertFalse(m["return_falls"].any() or m["return_outside"].any())
            self.assertEqual(m["return_vx_sum"][0], 0.)
            previous = env.state["trail_tip"].clone()
            env.reset_done(done, cfg)
            self.assertEqual(env.state["return_leg"].tolist(), [True, False, False, False])
            torch.testing.assert_close(env.state["trail_tip"][:3], previous[:3])
            torch.testing.assert_close(env.state["trail_tip"][3], env.state["uwb_xy"][3])
            self.assertFalse(env.state["wheel_gaps"][3].any())
