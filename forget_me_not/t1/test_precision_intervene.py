"""Native paired-physics checks without a GPU, external checkpoint or Warp."""
from types import SimpleNamespace
import unittest

import numpy as np

from . import gait, precision_eval, precision_intervene as probe


class InterventionTests(unittest.TestCase):
    def test_nominal_replay_and_foot_motion(self):
        env, _ = precision_eval._world(2, 8, "deploy")
        controller = SimpleNamespace(state=gait.GaitState(), frequency=1.65, duty=.60)
        observer = probe.Intervention(controller)
        cmd = np.array([.2, 0., 0.])
        peaks = []
        for _ in range(230):
            controller.state = gait.walk_advance(controller.state, cmd)
            issued = np.clip(gait.walk_reference(controller.state, cmd), *gait.LIMITS.T)
            state = env.data.qpos.copy(), env.toy_cooldown.copy(), env._last_ctrl.copy()
            observer.tick(env, None, None, cmd, issued, None)
            for old, live in zip(state, (env.data.qpos, env.toy_cooldown, env._last_ctrl)):
                np.testing.assert_array_equal(old, live)
            env._physics(issued)
            env.steps += 1
            peaks.append(env.tick_peak)
            if env.data.qpos[2] < .205 or env.data.xmat[env._base, 8] < .62:
                break
        self.assertGreater(len(observer.rows), 2)
        self.assertGreater(max(peaks), .5)
        for row in observer.rows:
            start = row["start"]
            self.assertEqual(row["nominal"]["peak_n"]["any"], max(peaks[start:start + probe.HORIZON]))
            self.assertLessEqual(row["max_roll_change_rad"], observer.roll_rad)
        paired = probe.summarize(observer.rows)
        self.assertLess(paired["minus"]["mean_lateral_delta_mm"], 0.)
        self.assertGreater(paired["plus"]["mean_lateral_delta_mm"], 0.)

    def test_residual_saturation_and_waypoint_censoring(self):
        env, _ = precision_eval._world(3, 1, "off")
        c = SimpleNamespace(state=gait.GaitState(.03, .2, twist=(.2, 0., 0.)), frequency=1.65, duty=.6)
        observer = probe.Intervention(c)
        env.tick_peak = 0.
        for tick in range(3):
            c.state = gait.GaitState(.03 + .03*tick, .2, twist=(.2, 0., 0.))
            issued = gait.walk_reference(c.state, c.state.twist)
            issued[0] += gait.SCALE[0]
            observer.tick(env, None, None, None, issued, None, returning=tick == 2)
            if tick == 1:
                self.assertEqual(observer.active[0].max_roll, 0.)
            env._physics(issued)
            env.steps += 1
        self.assertEqual(observer.truncated, 1)
        self.assertFalse(observer.rows or observer.active)
        with self.assertRaises(ValueError):
            probe.Intervention(c, .2)

    def test_directional_counts_and_missing_landing(self):
        def arm(hit):
            return dict(hit=dict.fromkeys(probe.GROUPS, hit), fall=False)
        row = dict(nominal=arm(True), minus=arm(False), plus=arm(True))
        other = dict(nominal=arm(False), minus=arm(False), plus=arm(True))
        paired = probe.summarize([row, other])
        self.assertEqual(paired["minus"]["any"]["avoided"], 1)
        self.assertEqual(paired["plus"]["selected"]["induced"], 1)
        self.assertEqual(paired["minus"]["front"]["risk_difference"], -.5)
        self.assertEqual(paired["plus"]["rear"]["risk_difference"], .5)
        self.assertIsNone(paired["minus"]["mean_lateral_delta_mm"])
        self.assertIsNone(probe.summarize([])["plus"]["any"]["risk_difference"])
