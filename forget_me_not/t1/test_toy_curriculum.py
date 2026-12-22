"""Strict prep windows and backward compatible course geometry for toy waypoints."""
import unittest

import numpy as np

from . import challenges
from .curriculum import Curriculum, EpisodeTracker
from .env import T1Env


class ToyCurriculumTests(unittest.TestCase):
    def test_prep_preserves_topology_and_original_level_zero(self):
        reference = challenges.layout("toys", np.random.default_rng(23), 0., .50)
        for level, count in ((-3, 1), (-2, 2), (-1, 3), (0, 4), (1, 6), (10, 96)):
            cfg = {}
            c = Curriculum(challenge="toys", level=level)
            c.apply(cfg)
            env = T1Env(seed=23, command_mode="waypoint", approach_m=.50, **cfg)
            env.reset()
            self.assertEqual(env.boxes.shape, (96, 5))
            self.assertEqual(sum(env.boxes[:, 4] > 0), count)
            np.testing.assert_array_equal(env.boxes[:min(4, count)], reference[:min(4, count)])
        for level in (-4, 11):
            with self.assertRaises(ValueError):
                Curriculum(challenge="toys", level=level)
        for terrain, difficulty in (("toys", -.4), ("toys", -.15), ("stones", -.1), ("bridge", -.1)):
            with self.assertRaises(ValueError):
                T1Env(terrain=terrain, difficulty=difficulty)
        with self.assertRaises(ValueError):
            Curriculum(challenge="bridge", level=-1)

    def test_strict_2048_windows_and_persistent_unlocks(self):
        c = Curriculum(challenge="toys", level=-3, window=2048)
        for level in (-3, -2, -1, 0):
            c.record(2048, 1331, 2048, 2048)
            self.assertEqual((c.level, c.streak), (level, 0))
            c.record(2048, 1332, 2048, 2048)
            self.assertEqual((c.level, c.streak), (level, 1))
            c.record(2047, 1331, 2047, 2047)
            c = Curriculum(**c.state())
            self.assertEqual((c.level, c.streak, c.attempts), (level, 1, 2047))
            c.record(1, 1, 1, 1)
            self.assertEqual((c.level, c.last_window_level, c.attempts), (level+1, level, 0))
            stats = EpisodeTracker(1, {"terrain": "toys"}, c).metrics()
            self.assertEqual(stats["toy_count"], challenges.toy_count(level+1))
            self.assertEqual(stats["last_window_level"], level)
            self.assertEqual(stats["window_size"], 2048)
            c = Curriculum(**c.state())
            self.assertEqual(c.min_level, -3)
        # Many arrivals but only 9% clean. Step back even after reaching L0.
        for level in (0, -1, -2, -3, -3):
            c.record(4300, 386, 4044, 404)
            c.record(4300, 386, 4044, 404)
            self.assertEqual(c.level, level)
        old = Curriculum(challenge="toys", level=1, window=2048)
        for _ in range(2):
            old.record(4300, 386, 4044, 404)
        self.assertEqual(old.level, 1)

    def test_simultaneous_finishes_and_partial_reset_do_not_leak(self):
        c = Curriculum(challenge="toys", level=-3, window=20)
        c.record(19, 13)
        c.record(2, 0)  # 13/21 is below threshold even though 13/20 would pass
        self.assertEqual(c.streak, 0)
        c.record(20, 13)
        tracker = EpisodeTracker(21, {"terrain": "toys"}, c)
        done = np.arange(21) < 20
        wins = np.arange(21) < 13
        zeros = np.zeros(21)
        tracker.step_arrays(zeros, done, done, zeros, wins)
        self.assertEqual((c.level, c.attempts), (-2, 0))
        self.assertEqual(tracker.config["difficulty"], -.2)
        tracker.step_arrays(zeros, ~done, ~done, zeros, ~done)
        self.assertEqual(c.attempts, 0)  # Previously unfinished one-toy lane
        tracker.step_arrays(zeros, ~done, ~done, zeros, ~done)
        self.assertEqual((c.attempts, c.wins), (1, 1))
