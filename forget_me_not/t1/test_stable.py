"""Regression tests for the opt-in route training configuration."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from . import route, runner, train
from .curriculum import Curriculum
from .env import T1Env
from .inference import T1Controller
from .policy import T1Policy
from .test_inference import _tick


class StableTests(unittest.TestCase):
    def test_direction(self):
        for vx in (-.2, 0., .2):
            self.assertLess(route.command(np, vx, .07, 0.)[1], 0.)
            cmd = route.command(np, vx, 0., .05)
            self.assertAlmostEqual(cmd[0], vx)
            self.assertLessEqual(cmd[1]*vx, 0.)
            self.assertLess(cmd[2], 0.)
            v = np.array([vx, 0., 0.])
            self.assertGreaterEqual(route.shaping(np, vx, 0., 1., v), route.shaping(np, vx, 0., 1., -v))
        self.assertTrue(route.exits(np, .5, .43, .4, 1.8, 2)["exit_lat_back"])
        self.assertFalse(route.exits(np, .5, .43, .4, 1.8, 2)["exit_heading"])

    def test_random_starts_and_pose(self):
        a, b, c = [T1Env(stable=True, seed=i).reset() for i in (42, 42, 43)]
        np.testing.assert_array_equal(a["pose"], b["pose"])
        self.assertNotEqual(a["pose"][1], c["pose"][1])
        ctrl = T1Controller(T1Policy(), stable=True)
        with self.assertRaisesRegex(ValueError, "route_pose"):
            _tick(ctrl, 0., 0.)
        _tick(ctrl, 0., 0., route_pose=(.04, .02))

    def test_two_windows(self):
        course = Curriculum(stable=True, window=2048)
        course.record(2048, 1800)
        self.assertEqual(course.streak, 0)
        course.record(2048, 1900)
        self.assertEqual(course.level, 0)
        course = Curriculum(**course.state())
        course.record(2048, 1900)
        self.assertEqual(course.level, 1)
        course.record(2048, 0)
        self.assertEqual(course.level, 1)
        course.record(2048, 0)
        self.assertEqual(course.level, 0)

    def test_fresh_protects_existing(self):
        with tempfile.TemporaryDirectory() as folder:
            args = runner.parser(True).parse_args(["--fresh", "--out", folder])
            path = Path(folder)/"latest.pt"
            path.write_bytes(b"saved")
            with self.assertRaisesRegex(ValueError, "empty output"):
                runner.run(args, True)
            self.assertEqual(path.read_bytes(), b"saved")

    def test_reject_large_kl(self):
        model = T1Policy()
        stream = train.Stream.start(model, 2, dict(terrain="flat", stable=True), 42)
        self.addCleanup(stream.envs.close)
        initial, batch = train.collect(model, stream, 6, compact=True)
        batch["old_logp"] += 1.
        opt = train.make_optimizer(model, 3.e-5)
        metrics = train.update(model, opt, initial, batch, 2, packed=True, target_kl=.015)
        self.assertEqual(metrics["kl_stop"], 1.)
        self.assertEqual(metrics["ppo_steps"], 0.)
        self.assertFalse(opt.state)
