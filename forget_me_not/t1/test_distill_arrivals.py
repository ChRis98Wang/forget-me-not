"""Disjoint arrival diagnostics for both controllers and first-traversal eval."""
from types import SimpleNamespace
import unittest

import torch

from .distill_rollout import Stream, _terminal_totals, episode_totals, report


def _row():
    done = torch.tensor([True] * 10 + [False])
    demo = torch.tensor([False] * 6 + [True] * 5)
    goal = torch.tensor([True] * 5 + [False] + [True] * 5)
    none = torch.zeros_like(done)
    info = dict(goal=goal, timeout=~goal, fall=none, outside=none, numeric_reset=none,
                episode_toy_events=torch.tensor([2, 3, 2, 3, 1, 9, 0, 4, 4, 4, 9]),
                episode_peak_toy_force_n=torch.tensor([60., 60., 60.5, 80., 70., 90.,
                                                       0., 50., 50., 90., 80.]))
    return done, demo, done, info


class ArrivalTest(unittest.TestCase):
    def check_counts(self, stats, gentle, events, peak, both):
        self.assertEqual(stats["gentle_goals"], gentle)
        self.assertEqual(stats["arrival_events_only"], events)
        self.assertEqual(stats["arrival_peak_only"], peak)
        self.assertEqual(stats["arrival_both"], both)
        self.assertEqual(stats["goals"], gentle + events + peak + both)

    def test_fast_matches_regular_across_controllers_and_ticks(self):
        done, demo, full, info = _row()
        fast, strong = _terminal_totals([(done, demo, full, info)] * 2, done)
        student = episode_totals(info, done & ~demo)
        teacher = episode_totals(info, done & demo)
        torch.testing.assert_close(fast, 2 * torch.stack((student, teacher)))
        self.check_counts(report(fast[0]), 2, 2, 4, 2)
        self.check_counts(report(fast[1]), 2, 4, 0, 2)
        self.assertEqual(strong.tolist(), [12, 10, 2, 2])
        self.assertEqual(report(student)["timeouts"], 1)
        self.assertEqual(report(teacher)["clean_goals"], 1)

    def test_empty_window_and_legacy_totals(self):
        empty, _ = _terminal_totals([], torch.zeros(1, dtype=torch.bool))
        for totals in empty:
            self.check_counts(report(totals), 0, 0, 0, 0)
            self.assertIsNone(report(totals)["gentle_goal_rate"])
        done, _, _, info = _row()
        totals = episode_totals(info, done)
        old = report(torch.tensor([10, 9, 1, 2, 0, 0, 1, 0, 32, 610.5]))
        self.assertEqual(report(totals[:10]), old)
        self.assertFalse(any(key.startswith("arrival_") for key in old))

    def test_evaluation_credits_only_first_traversal(self):
        done, _, _, info = _row()
        stream = Stream.__new__(Stream)
        stream.env = SimpleNamespace(max_episode_length=2, legs=SimpleNamespace(info=info))
        stream.reset = torch.ones_like(done)
        masks = iter([done, torch.ones_like(done)])
        stream._step = lambda *_: setattr(stream, "reset", next(masks))
        stats = report(stream.evaluate())
        self.assertEqual(stats["episodes"], 11)
        self.check_counts(stats, 2, 3, 2, 3)
