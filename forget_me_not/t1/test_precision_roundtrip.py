"""Strict two-leg evaluation with a scripted base path and the real UWB model."""
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import gait, precision_eval as ev


class RoundTripTest(unittest.TestCase):
    def run_path(self, path, *, contacts=(), spike=None, mode="ideal", paired=True):
        data = SimpleNamespace(qpos=np.zeros(32), qvel=np.zeros(32), xmat=np.eye(3).reshape(1, 9))
        data.qpos[2] = .37
        env = SimpleNamespace(data=data, dr=None, _base=0, toy_count=0, toy_peak=0., steps=0)
        ctrl = SimpleNamespace(reset=Mock(), step=Mock(), prev=np.zeros(12), state=gait.GaitState(),
                               enhanced_tof=True, depth_time_s=0.)
        observer = Mock()
        camera = Mock(return_value={})

        def advance(_):
            data.qpos[0] = path[min(env.steps, len(path)-1)]
            env.toy_count += int(env.steps in contacts)
            if env.steps == spike:
                env.toy_peak = 1.

        env._physics = advance
        with patch.object(ev, "_world", return_value=(env, None)), patch.object(ev, "_camera", return_value=camera):
            result = ev.trial(ctrl, 42, 2, "off", 0., .5, observer=observer, localization=mode, round_trip=paired)
        ctrl.reset.assert_called_once()
        self.assertEqual(camera.call_count, env.steps)
        self.assertEqual([c.kwargs["time_s"] for c in ctrl.step.call_args_list],
                         [i*gait.DT for i in range(env.steps)])
        return result, observer.tick.call_args_list

    def test_uwb_target_continuous_time_and_true_scoring(self):
        row, ticks = self.run_path([.2, .4, .3, .1], mode="uwb")
        self.assertTrue(row["clean_success"] and row["outbound_clean"] and row["return_reached"])
        self.assertEqual(row["turn_step"], 2)
        self.assertEqual([t.kwargs["returning"] for t in ticks], [False, False, True, True])
        self.assertEqual([t.args[2] for t in ticks], [0.]*4)
        np.testing.assert_allclose([t.args[3][4] for t in ticks], [4.5, 4.48, 4.5, 4.48])
        initial = ticks[0].kwargs["uwb_fix"][0][:2]
        self.assertGreater(np.linalg.norm(initial), 0.)
        np.testing.assert_array_equal(ticks[2].args[1], initial)
        self.assertAlmostEqual(row["final_error_m"], .1)
        self.assertAlmostEqual(row["distance_m"], .7)

    def test_contact_on_turn_and_arrival_and_unfinished_legs(self):
        clear, _ = self.run_path([.4, 0.])
        turn, _ = self.run_path([.4, 0.], contacts=(0, 1))
        home, _ = self.run_path([.4, 0.], spike=1)
        early, _ = self.run_path([0.])
        late, _ = self.run_path([.4])
        self.assertEqual(turn["first_collision_leg"], "outbound")
        self.assertEqual(turn["toy_events"], 2)
        self.assertEqual(home["first_collision_leg"], "return")
        self.assertFalse(turn["outbound_clean"])
        self.assertTrue(home["outbound_clean"])
        self.assertEqual((early["steps"], late["steps"]), (225, 226))
        rows = [clear, turn, home, early, late]
        self.assertEqual([r["clean_success"] for r in rows], [True, False, False, False, False])
        stats = ev.summarize(rows)
        self.assertEqual((stats["outbound_reached"], stats["outbound_clean"], stats["return_reached"]), (4, 3, 3))
        self.assertEqual((stats["first_collision_outbound"], stats["first_collision_return"]), (1, 1))
        self.assertEqual((stats["success_rate"], stats["timeouts"]), (.2, 2))

    def test_one_way_unchanged_and_minimum_distance(self):
        row, ticks = self.run_path([.4], paired=False)
        self.assertTrue(row["clean_success"])
        self.assertNotIn("returning", ticks[0].kwargs)
        self.assertNotIn("outbound_clean", row)
        with self.assertRaises(ValueError):
            ev.trial(None, 0, 4, "off", 0., .49, round_trip=True)
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            ev.main(["missing.pt", "--distance", ".49", "--round-trip"])
