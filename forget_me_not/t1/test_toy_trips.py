"""Closed-trip toy diagnostics are independent of rollout and display boundaries."""
import unittest

import numpy as np
import torch

from .monitor_stats import summarize
from .train import _ToyEpisodeTracker


class ToyTripTests(unittest.TestCase):
    def test_first_hits_across_rollouts_and_resets(self):
        tracker = _ToyEpisodeTracker(3, {"terrain": "toys"})
        z = np.zeros(3)

        def collect(reverse, done, first, back):
            for turn, end in zip(reverse, done):
                tracker.step_arrays(z, np.asarray(end, bool), np.asarray(turn, bool), z, z)
            tracker.record_contacts(dict(done=torch.tensor(done), toy_first_hit=torch.tensor(first),
                                         toy_back_events=torch.tensor(back)))
            return tracker.metrics()

        # Robot 0 hits on the way out, 1 returns clean, 2 ends before turning.
        a = collect([[0, 1, 0]], [[0, 0, 1]], [[1, 0, 0]], [[0, 0, 0]])
        self.assertEqual(a["reversals"], 0)
        self.assertEqual(a["toy_ended_first_out_wait"], 0)
        # Robot 1 hits at termination. Robot 2 hits while leaving the wait pad.
        # Robot 0 touches again on return, then ends another clean trip.
        b = collect([[1, 1, 1], [1, 0, 1]], [[1, 1, 0], [1, 0, 1]],
                    [[0, 1, 1], [0, 0, 0]], [[2, 1, 0], [0, 0, 2]])
        self.assertEqual(b["reversals"], 4)
        self.assertEqual(b["toy_clean_reversals"], 2)
        self.assertEqual(b["toy_ended_first_out_wait"], 2)
        self.assertEqual(b["toy_ended_first_back"], 1)
        self.assertEqual(tracker.metrics()["reversals"], 0)

    def test_warmup_and_nominal_window(self):
        cfg = dict(challenge="toys", course={"window": 2048})
        rows = {i: dict(level=i-4, toy_count=i, window_episodes=70, window_wins=34,
                        promotion_threshold=.65, window_size=100) for i in range(1, 5)}
        run = summarize(rows, cfg)
        self.assertEqual([p[5] for p in run["history"]], [-3, -2, -1, 0])
        self.assertEqual(run["course_size"], 100)
        l = run["latest"]
        self.assertEqual(l["window_target_wins"], 65)
        self.assertEqual(l["window_needed_wins"], 31)
        self.assertEqual(l["window_remaining"], 30)
        self.assertFalse(l["window_possible"])
        rows[4]["window_wins"] = 35
        self.assertTrue(summarize(rows, cfg)["latest"]["window_possible"])
        rows[4].update(window_episodes=90, window_wins=80, promotion_threshold=.800000011920929)
        self.assertEqual(summarize(rows, cfg)["latest"]["window_needed_wins"], 0)

    def test_atomic_course_snapshot_and_config_fallback(self):
        cfg = dict(challenge="toys", course={"window": 2048})
        a = dict(level=-2, toy_count=2, window_episodes=100, window_wins=80,
                 promotion_threshold=.65, last_window_level=-3, last_window_rate=.7)
        b = dict(level=-1, toy_count=3, window_episodes=0, window_size=512, promotion_threshold=.8)
        run = summarize({1: a, 2: b}, cfg)
        l = run["latest"]
        self.assertEqual((l["course_step"], l["level"], l["toy_count"]), (1, -2, 2))
        self.assertEqual((run["course_size"], l["window_target_wins"]), (2048, 1332))
        self.assertEqual((l["last_window_level"], l["last_window_rate"]), (-3, .7))
        b["window_wins"] = 0
        l = summarize({1: a, 2: b}, cfg)["latest"]
        self.assertEqual((l["course_step"], l["level"], l["toy_count"]), (2, -1, 3))
        self.assertEqual(l["window_target_wins"], 410)
        self.assertIsNone(l["last_window_level"])
        self.assertIsNone(l["last_window_rate"])

    def test_weighting_empty_and_legacy(self):
        a = dict(episodes=10, successes=3, reversals=8, toy_clean_reversals=5,
                 toy_ended_first_out_wait=5, toy_ended_first_back=2)
        b = dict(episodes=2, successes=0, reversals=1, toy_clean_reversals=0,
                 toy_ended_first_out_wait=1, toy_ended_first_back=0)
        view = summarize({1: a, 2: b}, {"env": {"toy_corridor": True}, "toy_objective": "footprint_v3"})
        self.assertTrue(view["setup"]["toy_corridor"])
        self.assertEqual(view["setup"]["toy_objective"], "footprint_v3")
        stats = view["windows"]["100"]
        self.assertEqual(stats["toy_clean_entry_rate"], 5/12)
        self.assertEqual(stats["toy_clean_share"], 5/9)
        self.assertEqual(stats["toy_clean_return_rate"], 3/5)
        self.assertEqual(stats["toy_ended_first_out_wait"], 6)
        self.assertIsNone(view["cutoff"]["toy_clean_return_rate"])
        self.assertEqual(view["cutoff"]["toy_clean_entry_rate"], 0.)
        empty = summarize({1: dict.fromkeys(a, 0)}, {})
        self.assertIsNone(empty["windows"]["100"]["toy_clean_entry_rate"])
        self.assertIsNone(empty["cutoff"]["toy_clean_share"])
        for old in (dict(episodes=3, successes=1, toy_first_hits=20),
                    dict(episodes=3, successes=1, toy_clean_reversals=1)):
            mixed = summarize({1: a, 2: old}, {})
            self.assertNotIn("toy_corridor", mixed["setup"])
            self.assertNotIn("toy_clean_return_rate", mixed["windows"]["100"])
            self.assertNotIn("toy_clean_entry_rate", mixed["cutoff"])


if __name__ == "__main__":
    unittest.main()
