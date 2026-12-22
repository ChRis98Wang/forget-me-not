"""Offline teacher selection, independent of trained networks and GPU availability."""
import json
import unittest

from .distill_select import select_teacher


def report(toys, *teachers, n=20, seeds=(101, 102)):
    results = []
    for name, goals, gentle, clean, faults in teachers:
        counts = dict(episodes=n, goals=goals, gentle_goals=gentle, clean_goals=clean, faults=faults)
        results.append(dict(sha256=name * 64, checkpoint=name + ".pt", iteration=26638,
                            layouts=[dict(seed=seed, **counts) for seed in seeds],
                            summary={k: v * len(seeds) for k, v in counts.items()}))
    return dict(task="toys-distill", mode="teacher", dr="deploy", toys=toys, num_envs=n, results=results)


class TeacherSelectionTest(unittest.TestCase):
    def setUp(self):
        self.easy = report(4, ("a", 16, 13, 12, 0), ("b", 19, 18, 16, 0))
        self.hard = report(80, ("b", 7, 1, 0, 0), ("a", 8, 5, 3, 0), n=10)

    def test_equal_level_weighting_and_exact_student_thresholds(self):
        self.hard["results"][0]["layouts"].reverse()
        result = select_teacher([self.hard, self.easy])
        json.dumps(result, allow_nan=False)
        # A wins on mean gentle rate (.575 vs .50), even though B has 19 vs 18
        # gentle goals per pair of layouts and wins the 4-toy level outright.
        winner = result["winner"]
        self.assertEqual(winner["checkpoint"], "a.pt")
        self.assertEqual(winner["iteration"], 26638)
        self.assertEqual(winner["sha256"], "a" * 64)
        self.assertAlmostEqual(winner["macro_gentle_goal_rate"], .575)
        self.assertAlmostEqual(winner["macro_clean_goal_rate"], .45)
        self.assertAlmostEqual(winner["macro_goal_rate"], .8)
        self.assertEqual([s["toys"] for s in winner["levels"]], [4, 80])

    def test_equal_gentle_then_clean_then_goal(self):
        same = report(4, ("a", 16, 15, 13, 0), ("b", 16, 15, 13, 0))
        for challenger in (("b", 19, 15, 12, 0), ("b", 20, 15, 11, 0)):
            hard = report(64, ("a", 19, 15, 11, 0), challenger)
            self.assertEqual(select_teacher([same, hard])["winner"]["checkpoint"], "b.pt")

    def test_disqualify_numerical_faults_or_insufficient_l0_performance(self):
        hard = report(64, ("a", 19, 17, 14, 1), ("b", 12, 6, 3, 0))
        result = select_teacher([self.easy, hard])
        self.assertEqual(result["winner"]["checkpoint"], "b.pt")
        self.assertEqual(result["ranking"][1]["faults"], 2)
        for challenger in (("b", 15, 14, 10, 0), ("b", 16, 12, 10, 0)):
            bad = report(4, ("a", 20, 20, 19, 0), challenger)
            result = select_teacher([bad, hard])
            self.assertIsNone(result["winner"])
            self.assertEqual(len(result["ranking"]), 2)
            self.assertTrue(all(r["reason"] for r in result["ranking"]))

    def test_no_pick_for_unmatched_or_incomplete_inputs(self):
        from copy import deepcopy
        a, b = ("a", 19, 14, 10, 0), ("b", 16, 14, 10, 0)
        invalid = [
            [], [self.easy], [self.hard, report(16, a, b)], [self.easy, self.easy],
            [self.easy, report(64, a)], [self.easy, report(64, a, a)],
            [self.easy, report(64, a, b, seeds=(100,))],
            [self.easy, report(64, a, b, seeds=(100, 100))],
            [self.easy, report(64, a, ("c", *b[1:]))],
            [self.easy, dict(self.hard, dr="off")], [self.easy, dict(self.hard, mode="student")],
            [self.easy, dict(self.hard, num_envs=11)],
        ]
        for key, value in (("seed", 130), ("episodes", 8), ("goals", None), ("faults", -1)):
            bad = deepcopy(self.hard)
            bad["results"][1]["layouts"][0][key] = value
            invalid.append([self.easy, bad])
        bad = deepcopy(self.hard)
        bad["results"][1]["summary"]["gentle_goals"] += 1
        invalid.append([self.easy, bad])
        for i, reports in enumerate(invalid):
            with self.subTest(i=i):
                result = select_teacher(reports)
                self.assertIsNone(result["winner"])
                self.assertTrue(result["reason"])
                self.assertEqual(result["ranking"], [])


if __name__ == "__main__":
    unittest.main()
