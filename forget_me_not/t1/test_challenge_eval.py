"""Challenge evaluation keeps terrain selection, return filters and per-episode counts."""
from contextlib import redirect_stdout
import io
import json
import unittest
from unittest.mock import patch

import numpy as np

from . import evaluate


class _Trip:
    max_steps = 3
    boxes = np.array([[0., 0., .1, .1, top] for top in (.02, -.1, .05)])

    def reset(self):
        self.n = 0
        return self.obs()

    def obs(self):
        return dict(pose=np.array([0., 0., (.37, .45, .49, .37)[self.n], 0.]),
                    velocity=np.zeros(3), command=np.array([(.2, 0., -.2, 0.)[self.n], 0., 0.]))

    def step(self, action):
        self.n += 1
        done = self.n == self.max_steps
        info = dict(toy_events=int(self.n > 1), toy_back_events=int(done),
                    toy_peak_n=(0., 45., 16.)[self.n - 1], arrived=done, gentle=done,
                    success=False, gait_match=1., fall=False, outside=False)
        return self.obs(), 0., done, False, info


class ChallengeEvalTest(unittest.TestCase):
    def test_native_layout_reporting(self):
        for name, count in (("stairs", 4), ("bridge", 7), ("toys", 4)):
            with self.subTest(name=name):
                env = evaluate.T1Env(terrain=name, difficulty=0., seed=9, camera="tof_main")
                env.max_steps = 1
                result = evaluate.episode(env, None)
                self.assertEqual(result["obstacle_count"], count)
                self.assertTrue(result["timeout"])
                self.assertGreater(result["max_top_m"], 0.)
                json.dumps(result, allow_nan=False)

    def test_clean_vs_contact_arrivals(self):
        trip = evaluate.episode(_Trip(), None)
        self.assertEqual(trip["first_reverse_step"], 2)
        self.assertEqual(trip["obstacle_count"], 2)
        self.assertEqual(trip["max_top_m"], .05)
        self.assertAlmostEqual(trip["max_base_height_gain_m"], .12)
        clean = dict(trip, success=True, clean=True, toy_events=0, toy_peak_n=0.,
                     toy_out_wait_events=0, toy_back_events=0)
        fall = dict(clean, arrived=False, clean=False, gentle=False, success=False, fall=True,
                    first_reverse_step=None)
        summary = evaluate.summarize([trip, clean, fall])
        self.assertEqual(summary["arrival_rate"], 2/3)
        self.assertEqual(summary["gentle_rate"], 2/3)
        self.assertEqual(summary["clean_rate"], 1/3)
        self.assertEqual(summary["toy_events"], 2)
        self.assertEqual(summary["toy_out_wait_events"], 1)
        self.assertEqual(summary["toy_back_events"], 1)
        self.assertEqual(summary["toy_back_events_per_return"], .5)
        self.assertIsNone(evaluate.summarize([fall])["toy_back_events_per_return"])
        self.assertEqual(summary["toy_peak_n"], 45.)

    def test_difficulty_keeps_selected_terrain(self):
        for saved, selected, expected in (("stones", "stairs", "stairs"),
                                          ("stones", "bridge", "bridge"),
                                          ("toys", None, "toys"), ("flat", None, "stones")):
            ckpt = dict(profile="paper", env=dict(terrain=saved, camera="tof_main"), model={})
            args = ["--checkpoint", "test.pt", "--difficulty", ".35", "--episodes", "1"]
            if selected:
                args += ["--terrain", selected]
            with (
                self.subTest(saved=saved, selected=selected),
                patch.object(evaluate.torch, "load", return_value=ckpt),
                patch.object(evaluate.torch, "set_num_threads"),
                patch("forget_me_not.t1.policy.T1Policy"),
                patch.object(evaluate, "episode", return_value=evaluate.episode(_Trip(), None)),
                redirect_stdout(io.StringIO()) as output,
            ):
                evaluate.main(args)
                report = json.loads(output.getvalue())
                self.assertEqual(report["env"]["terrain"], expected)
                self.assertEqual(report["env"]["difficulty"], .35)
