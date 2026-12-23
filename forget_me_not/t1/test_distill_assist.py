"""Plateau help affects the next rollout, never the independent success gates."""
from dataclasses import asdict
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .distill import options
from .distill_assist import PlateauAssist, configure
from .distill_course import Course


def score(n=256, g=246, q=208, faults=0):
    return dict(episodes=n, goals=g, gentle_goals=q, faults=faults)


class PlateauTest(unittest.TestCase):
    def setUp(self):
        self.course = Course.start(80, adaptive=True, progressive_dr=True)
        self.course.level = self.course.levels.index(12)
        self.assist = PlateauAssist()

    def step(self, student=None, teacher=None, steps=128, beta=0.):
        window = self.course.advance(student or score(2566, 2346, 310), 100, 25)
        before = asdict(self.course)
        log = self.assist.advance(window, teacher or score(), steps, beta)
        self.assertEqual(before, asdict(self.course))
        return window, log

    def test_reported_windows_and_decay(self):
        # Rounded student counts from the three logged windows. Same-period
        # demonstration totals are illustrative, not copied from the 100-iter aggregate.
        for n, g, q in ((2672,2496,314), (2537,2346,297), (2566,2346,310)):
            window, log = self.step(score(n,g,q))
            self.assertEqual(window["course_decision"], "hold")
            self.assertEqual(log["plateau_probability"], 0.)
        self.assertTrue(log["plateau_boost_started"])
        self.assertEqual(self.course.toys, 12)
        self.assertEqual(self.assist.probability, .25)
        for _ in range(10):
            self.step(steps=80)
        self.assertEqual(self.assist.probability, .25)
        self.step(steps=400)
        self.assertEqual(self.assist.probability, .125)
        self.assist = PlateauAssist(**asdict(self.assist))
        self.step(steps=400)
        self.assertEqual(self.assist.probability, 0.)
        for _ in range(25):
            self.assertFalse(self.step()[1]["plateau_boost_started"])
        self.assertEqual(self.assist.rest_left, 0)
        self.assertEqual(self.assist.misses, 0)

    def test_unmatched_windows_and_bad_demonstrations(self):
        for kwargs in [dict(teacher=score(63,63,63)), dict(teacher=score(q=80)),
                       dict(teacher=score(faults=1)), dict(teacher=score(g=130,q=125)),
                       dict(student=score(2200,1400,200)), dict(student=score(2200,2000,275,1)),
                       dict(teacher=score(0,0,0)), dict(beta=.05),
                       dict(student=score(2100,1900,920),teacher=score(100,95,50))]:
            with self.subTest(kwargs=kwargs):
                self.step()
                self.step()
                self.step(**kwargs)
                self.assertEqual(self.assist.probability, 0.)
                self.assertEqual(self.assist.misses, 0)

    def test_counts_partial_window_resume_and_promotion(self):
        self.step()
        self.step()
        self.step(score(1703,1594,233), score(32,32,30))
        self.assertEqual(self.assist.episodes, 32)
        self.assertEqual(self.assist.misses, 2)
        self.course = Course(**asdict(self.course))
        self.assist = PlateauAssist(**asdict(self.assist))
        _, log = self.step(score(850,780,120),score(32,32,29))
        self.assertEqual(log["plateau_teacher_episodes"],64)
        self.assertTrue(log["plateau_boost_started"])
        self.assertEqual(self.step(score(2100,1850,1000))[0]["course_decision"], "pass")
        self.assertEqual(self.assist.probability, 0.)
        self.assertEqual(self.step(score(2100,1850,1000))[0]["course_decision"], "promote")
        self.assertEqual(self.course.toys, 16)
        self.assertEqual(self.assist, PlateauAssist())
        self.assertEqual(self.course.teacher_floor(101,128),.25)

    def test_opt_in_restores_and_never_runs_in_ppo_or_eval(self):
        with TemporaryDirectory() as d:
            latest = Path(d) / "latest.pt"
            latest.touch()
            base = ["--toy-root",".","--resume",str(latest),"--teacher","t","--demo-fraction",".125"]
            self.assertIsNone(configure(options(base), self.course, {}, None))
            enabled = options(base+["--plateau-assist"])
            self.step(score(1703,1594,233))
            self.assist = configure(enabled, self.course, {}, None)
            self.assertTrue(self.assist.skip_window)
            self.step()
            self.assertEqual(self.assist.misses,0)
            self.step()
            saved = {"plateau_assist":asdict(self.assist)}
            self.assertEqual(configure(options(base), self.course, saved, None), self.assist)
            self.assertIsNone(configure(options(base+["--no-plateau-assist"]), self.course, saved, None))
            with self.assertRaises(ValueError):
                configure(options(base), self.course, saved, object())
            with self.assertRaises(ValueError):
                configure(enabled, None, {}, None)
            for args in (["--toys","12"], ["--eval-teacher"], ["--ppo-from","p"]):
                with self.assertRaises(SystemExit):
                    options(["--toy-root",".","--teacher","t","--plateau-assist"]+args)
