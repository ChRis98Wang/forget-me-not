"""Fixed-speed override and heading-frame tracking in direct stair evaluation."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import evaluate
from .policy import T1Policy


class _Trip:
    stair_velocity = True
    boxes = np.empty((0, 5))
    max_steps = 3

    def reset(self):
        self.n = 0
        return self._obs()

    def _obs(self):
        command = [(.2, -.06, .12), (0., 0., 0.), (-.25, .03, -.18), (-.33, .04, .1)][self.n]
        # A deliberately different body-frame velocity catches use of the wrong frame.
        return dict(pose=np.zeros(4), velocity=np.array([4., 3., 0.]), command=np.array(command))

    def step(self, action):
        self.n += 1
        done = self.n == self.max_steps
        info = dict(vx_mae=.03*self.n, vy_mae=.04*self.n, wz_mae=.1*self.n,
                    toy_events=0, toy_back_events=0, toy_peak_n=0., arrived=done,
                    gentle=done, success=done, gait_match=1., fall=False, outside=False)
        return self._obs(), 0., done, False, info


class VelocityEvalTests(unittest.TestCase):
    def test_pre_action_commands_and_post_action_errors(self):
        result = evaluate.episode(_Trip(), None)
        self.assertEqual(result["first_reverse_step"], 2)
        self.assertNotIn("waypoint_hits", result)
        self.assertAlmostEqual(result["mean_abs_cmd_vx"], .15)
        self.assertAlmostEqual(result["mean_abs_cmd_vy"], .03)
        self.assertAlmostEqual(result["mean_abs_cmd_wz"], .10)
        self.assertAlmostEqual(result["vx_mae"], .06)
        self.assertAlmostEqual(result["vy_mae"], .08)
        self.assertAlmostEqual(result["wz_mae"], .20)
        self.assertAlmostEqual(result["mean_xy_velocity_error_m_s"], .10)
        other = _Trip()
        other.max_steps = 1
        summary = evaluate.summarize([result, evaluate.episode(other, None)])
        self.assertAlmostEqual(summary["vx_mae"], .0525)
        self.assertAlmostEqual(summary["mean_abs_cmd_vx"], .1625)
        self.assertAlmostEqual(summary["mean_xy_velocity_error_m_s"], .0875)

    def test_checkpoint_speed_and_terrain(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        original = evaluate.episode

        def short(env, *args, **kwargs):
            env.max_steps = 2
            return original(env, *args, **kwargs)

        def report(*args):
            with patch.object(evaluate, "episode", short), redirect_stdout(StringIO()) as output:
                evaluate.main([*args, "--episodes", "1"])
            return json.loads(output.getvalue())

        with TemporaryDirectory() as root:
            path = Path(root) / "checkpoint.pt"
            checkpoint = dict(profile="small", env=dict(terrain="bridge", stable=True, speed=.2,
                                                        command_mode="velocity", stair_velocity=True),
                              model=T1Policy().state_dict())
            torch.save(checkpoint, path)
            args = ("--checkpoint", str(path))
            sampled = report(*args)
            self.assertFalse(sampled["env"].get("fixed_speed", False))
            self.assertEqual(sampled["env"]["terrain"], "bridge")
            self.assertGreater(sampled["summary"]["mean_abs_cmd_vx"], 0.)
            fixed = report(*args, "--terrain", "stairs", "--difficulty", "1.8", "--speed", ".17")
            self.assertTrue(fixed["env"]["fixed_speed"])
            self.assertEqual(fixed["env"]["terrain"], "stairs")
            self.assertAlmostEqual(fixed["episodes"][0]["max_top_m"], .80)
            self.assertAlmostEqual(fixed["summary"]["mean_abs_cmd_vx"], .17)
            self.assertEqual(fixed["summary"]["mean_abs_cmd_vy"], 0.)
            self.assertEqual(fixed["summary"]["mean_abs_cmd_wz"], 0.)
            toy = report(*args, "--terrain", "toys", "--difficulty", "0", "--speed", ".50")
            self.assertAlmostEqual(toy["summary"]["mean_abs_cmd_vx"], .50)
            self.assertEqual(toy["env"]["terrain"], "toys")
            for bad in (("--speed", "nan"), ("--speed", ".09"), ("--speed", ".51"),
                        ("--terrain", "stones"), ("--difficulty", "1.9")):
                with self.subTest(bad=bad), self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                    report(*args, *bad)
            checkpoint["env"].pop("stair_velocity")
            torch.save(checkpoint, path)
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                report(*args, "--speed", ".2")
            self.assertNotIn("vx_mae", report(*args)["summary"])
