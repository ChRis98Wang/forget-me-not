"""Student-only distillation windows and level transitions."""
from dataclasses import asdict
import unittest

from .challenges import COUNTS
from .distill_course import Course


def scores(n, goals, gentle, faults=0):
    return dict(episodes=n, goals=goals, gentle_goals=gentle, faults=faults)


class DistillCourseTest(unittest.TestCase):
    def test_resume_partial_window_and_pass_exact_thresholds(self):
        course = Course()
        self.assertEqual((course.level, course.toys), (0, 4))
        self.assertEqual(course.observe(scores(2047, 1640, 1332)), "collect")
        course = Course(**asdict(course))
        before = asdict(course)
        self.assertEqual(course.observe(scores(0, 0, 0)), "collect")
        self.assertEqual(asdict(course), before)
        # All 13 simultaneous finishes count, leaving exactly 80% and 65%.
        self.assertEqual(course.observe(scores(13, 8, 7)), "pass")
        self.assertEqual(course.streak, 1)
        course = Course(**asdict(course))
        self.assertEqual(course.observe(scores(2048, 1639, 1332)), "promote")
        self.assertEqual((course.level, course.toys, course.streak), (1, 6, 0))
        self.assertEqual((course.episodes, course.goals, course.gentle_goals, course.faults), (0, 0, 0, 0))

    def test_bad_windows_break_streak_without_demotion(self):
        course = Course(level=2)
        for bad in (scores(2048, 1638, 1332), scores(2048, 1639, 1331), scores(2048, 2047, 2047, 1)):
            with self.subTest(bad=bad):
                self.assertEqual(course.observe(scores(2048, 2048, 2048)), "pass")
                self.assertEqual(course.observe(bad), "hold")
                self.assertEqual((course.level, course.streak, course.faults), (2, 0, 0))

    def test_simultaneous_failures_cannot_be_truncated_at_threshold(self):
        course = Course()
        self.assertEqual(course.observe(scores(2047, 2047, 1332)), "collect")
        self.assertEqual(course.observe(scores(3, 3, 0)), "hold")

    def test_single_level_advances_then_stops_at_96(self):
        course = Course()
        for level, count in enumerate(COUNTS):
            self.assertEqual((course.level, course.toys), (level, count))
            self.assertEqual(course.observe(scores(2048, 2048, 2048)), "pass")
            decision = "complete" if level == len(COUNTS) - 1 else "promote"
            self.assertEqual(course.observe(scores(2048, 2048, 2048)), decision)
        self.assertEqual(course.toys, 96)

    def test_map_rollover_and_promotion_restore(self):
        c = Course()
        a = c.advance(scores(1100, 950, 840), 1, 1)
        self.assertEqual((c.layout, c.episodes, a["course_decision"]), (1, 1100, "collect"))
        c = Course(**asdict(c))
        self.assertEqual(c.advance(scores(948, 850, 830), 2, 100)["course_decision"], "pass")
        a = c.advance(scores(2048, 1800, 1500), 3, 100)
        self.assertEqual((a["level"], a["next_toys"], a["window_episodes"]), (0, 6, 2048))
        c = Course(**asdict(c))
        self.assertEqual((c.layout, c.layout_steps, c.episodes), (2, 0, 0))
        self.assertEqual((c.teacher_floor(4), c.teacher_floor(54)), (.25, 0.))

    def test_explicit_teacher_reference_only_affects_matching_level(self):
        import json
        from unittest.mock import Mock
        path = Mock()
        path.read_text.return_value = json.dumps(dict(
            task="toys-distill", mode="teacher", dr="deploy", toys=64, results=[
                dict(sha256="c", summary=scores(768, 576, 192))]))
        c = Course()
        with self.assertRaises(ValueError):
            c.add_reference(path, "another")
        c.add_reference(path, "c")
        self.assertEqual(c.thresholds(), (.8, .65))
        c = Course(**asdict(c))
        c.level = COUNTS.index(64)
        self.assertEqual(c.thresholds(), (.75, .25))
        self.assertEqual(c.observe(scores(2048, 1536, 512)), "pass")
