"""80-toy teacher pinning, course migration and held-out DR calibration."""
from dataclasses import asdict
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import distill
from .distill_course import Course, LEGACY_LEVELS, LEVELS


class Course80Test(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.live = self.out / "live.pt"
        self.live.write_bytes(b"teacher at 80")
        self.args = distill.options(["--toy-root", ".", "--teacher", str(self.live),
                                     "--teacher-toys", "80", "--out", tmp.name, "--calibrate-course"])

    def test_explicit_teacher_guard_and_pin(self):
        def load(p, risk):
            return SimpleNamespace(sha256=distill.digest(p), toys=80 if b"80" in p.read_bytes() else 64)
        with patch("forget_me_not.t1.distill_teacher.load_teacher", side_effect=load):
            teacher = distill._training_teacher(self.args)
            self.live.write_bytes(b"replaced with 64")
            self.assertEqual(distill.digest(self.out / "frozen_teacher.pt"), teacher.sha256)
            (self.out / "latest.pt").touch()
            resume = distill.options(["--toy-root", ".", "--resume", str(self.out / "latest.pt")])
            resume.risk_weight = 0.
            self.assertEqual(distill._training_teacher(resume).sha256, teacher.sha256)
            with self.assertRaises(FileExistsError):
                distill._training_teacher(self.args)
            self.assertEqual(distill.digest(self.out / "frozen_teacher.pt"), teacher.sha256)
            self.args.out = self.out / "new"
            self.args.out.mkdir()
            with self.assertRaisesRegex(ValueError, "80-toy"):
                distill._training_teacher(self.args)
            self.assertFalse((self.args.out / "frozen_teacher.pt").exists())
            with self.assertRaisesRegex(ValueError, "80-toy"):
                distill._check_teacher(self.args, SimpleNamespace(toys=None))

    def test_new_course_and_legacy_resumes(self):
        c = distill._course(self.args, 80, {})
        self.assertEqual(c.levels, LEVELS[:-1])
        self.assertEqual(distill._course(self.args, 64, {}).levels, LEVELS)
        ok = dict(episodes=2048, goals=1800, gentle_goals=1600, faults=0)
        for count in c.levels:
            self.assertEqual(c.toys, count)
            self.assertEqual(c.observe(ok), "pass")
            c = Course(**asdict(c))
            self.assertEqual(c.observe(ok), "complete" if count == 80 else "promote")
        self.assertEqual(c.toys, 80)
        self.args.resume = True
        ck = dict(course=asdict(c), config=dict(curriculum="student_v2", course_max_toys=80))
        self.assertEqual(distill._course(self.args, 80, ck).toys, 80)
        self.args.course_max_toys = 96
        with self.assertRaises(ValueError):
            distill._course(self.args, 80, ck)
        old = dict(course=dict(level=10, streak=1), config=dict(curriculum="student_v1"))
        legacy = distill._course(self.args, 80, old)
        self.assertEqual((legacy.levels, legacy.toys, legacy.streak), (LEGACY_LEVELS, 96, 1))
        self.args.course_max_toys = None
        self.assertIsNone(distill._course(self.args, 80, dict(config=dict(toys=4))))
        self.assertEqual(self.args.toys, 4)

    def test_fixed_conflicts(self):
        base = ["--toy-root", ".", "--teacher", "t", "--toys", "80"]
        for flags in (["--course-max-toys", "80"], ["--calibrate-course"]):
            with self.assertRaises(SystemExit):
                distill.options(base + flags)

    def test_independent_teacher_references_and_fault_rejection(self):
        pinned = self.out / "frozen_teacher.pt"
        pinned.write_bytes(self.live.read_bytes())
        t = SimpleNamespace(sha256=distill.digest(pinned))
        c = Course.start(80)
        def evaluate(a):
            self.assertTrue(a.eval_teacher and a.eval)
            self.assertEqual(a.teacher, [pinned])
            self.assertEqual(a.seed, self.args.seed + 1_000_000)
            per = dict(episodes=256, goals=160, gentle_goals=64, faults=int(a.toys == 64))
            entry = dict(sha256=t.sha256, layouts=[dict(seed=a.seed+i, **per) for i in range(3)],
                         summary={k: 3*v for k,v in per.items()})
            data = dict(mode="teacher", task="toys-distill", dr="deploy", toys=a.toys,
                        num_envs=256, results=[entry])
            (a.out / "evaluation.json").write_text(json.dumps(data))
        with patch.object(distill, "evaluate", side_effect=evaluate) as ev:
            distill._calibrate(self.args, c, t, 3)
            ev.assert_not_called()
            c.level = LEVELS.index(64)
            distill._calibrate(self.args, c, t, 3)
            self.assertEqual(c.thresholds(), (.80, .65))
            self.assertEqual(c.rejected_references[64], "faults")
            c.level += 1
            distill._calibrate(self.args, c, t, 3)
            self.assertEqual(c.thresholds(), (.625, .25))
            self.assertEqual(c.episodes, 0)
            distill._calibrate(self.args, Course(**asdict(c)), t, 3)
            self.assertEqual(ev.call_count, 2)
            changed = Course.start(80)
            changed.level = c.level
            with self.assertRaises(ValueError):
                distill._calibrate(self.args, changed, t, 4)
