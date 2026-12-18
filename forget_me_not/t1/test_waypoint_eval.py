"""Waypoint evaluation, return ablations and viewer-only route markers."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import mujoco
import numpy as np
import torch

from . import evaluate
from .policy import T1Policy


class _Dwell:
    """Overshoot a far point, wait, then move toward a target behind the robot."""
    command_mode = "waypoint"
    boxes = np.empty((0, 5))
    path = np.column_stack((np.arange(6), np.zeros(6)))
    max_steps = 4

    def reset(self):
        self.n = 0
        return self._obs(0.)

    def _obs(self, measured):
        self.stage, self.wp_index, self.vx = (
            ("out", 5, .2), ("wait", 5, 0.), ("wait", 5, 0.), ("back", 4, -.2), ("back", 3, -.2)
        )[self.n]
        return dict(pose=np.zeros(4), velocity=np.array([measured, 0., 0.]),
                    command=np.array([.3 if self.n == 0 else -.3, .2, 0., 1., .8], np.float32),
                    depth=np.ones((2, 2), np.float32), fresh=True, proprio=np.zeros(1, np.float32))

    def step(self, action):
        self.n += 1
        info = dict(waypoint_hit=self.n in (1, 4), waypoint_switch=self.n in (1, 4),
                    waypoint_error_m=.02 if self.n == 1 else .1,
                    toy_events=0, toy_back_events=0, toy_peak_n=0., gait_match=1.,
                    arrived=False, gentle=False, success=False, fall=False, outside=False)
        return self._obs(self.vx), 0., False, self.n == self.max_steps, info


class _Actor:
    def __init__(self):
        self.calls = []

    def initial(self, count):
        return 0

    def act(self, proprio, command, depth, fresh, state):
        self.calls.append((state, fresh.item(), depth.mean().item()))
        return torch.zeros(1, 12), state + 1, {}


class WaypointEvalTest(unittest.TestCase):
    def test_return_starts_after_dwell_and_events_use_pre_step_target(self):
        actor = _Actor()
        row = evaluate.episode(_Dwell(), actor, blind_return=True, clear_return=True)
        self.assertEqual(row["first_reverse_step"], 3)
        self.assertEqual(actor.calls, [(0, True, 1.), (1, True, 1.), (2, True, 1.), (0, False, 0.)])
        self.assertAlmostEqual(row["mean_xy_velocity_error_m_s"], 0.)
        self.assertEqual(row["waypoint_path_xy_m"], _Dwell.path.tolist())
        self.assertEqual(row["waypoint_events"], [
            dict(step=0, stage="out", target_index=5, hit=True, switch=True, error_m=.02),
            dict(step=3, stage="back", target_index=4, hit=True, switch=True, error_m=.1),
        ])
        summary = evaluate.summarize([row, row])
        self.assertEqual((summary["waypoint_hits"], summary["waypoint_switches"]), (4, 4))
        self.assertAlmostEqual(summary["mean_waypoint_hit_error_m"], .06)
        actor = _Actor()
        evaluate.episode(_Dwell(), actor, occlude_return=True)
        self.assertEqual(actor.calls[-2:], [(2, True, 1.), (3, True, 6.)])

    def test_terrain_aware_markers_are_viewer_only(self):
        env = evaluate.T1Env(terrain="stairs", command_mode="waypoint")
        env.reset()
        count = env.model.ngeom
        scene = mujoco.MjvScene(env.model, maxgeom=6)
        for active in (1, 5, 0):
            env.wp_index = active
            evaluate._waypoint_markers(scene, env)
            self.assertEqual(scene.ngeom, 6)
            self.assertEqual(scene.geoms[0].label, "Home")
            self.assertEqual(np.argmax([g.size[0] for g in scene.geoms]), active)
            xyz = np.array([g.pos for g in scene.geoms])
            np.testing.assert_allclose(xyz[:, :2], env.path)
            np.testing.assert_allclose(xyz[:, 2], env.height_at(env.path) + .09)
        self.assertEqual(env.model.ngeom, count)

    def test_reference_and_checkpoint_modes(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        original = evaluate.episode

        def short(env, *args, **kwargs):
            env.max_steps = 1
            return original(env, *args, **kwargs)

        def report(*args):
            with patch.object(evaluate, "episode", short), redirect_stdout(StringIO()) as output:
                evaluate.main([*args, "--terrain", "toys", "--episodes", "1"])
            return json.loads(output.getvalue())

        ref = report("--reference", "--command-mode", "waypoint")
        self.assertEqual(report("--reference", "--waypoint"), ref)
        self.assertEqual(len(ref["episodes"][0]["waypoint_path_xy_m"]), 6)
        self.assertIsNone(ref["summary"]["mean_waypoint_hit_error_m"])
        with TemporaryDirectory() as root:
            path = Path(root) / "checkpoint.pt"
            for mode in ("waypoint", "velocity"):
                env = {} if mode == "velocity" else dict(command_mode=mode)
                model = T1Policy(command_mode=mode)
                torch.save(dict(profile="small", env=env, model=model.state_dict()), path)
                result = report("--checkpoint", str(path))
                self.assertEqual(result["env"]["command_mode"], mode)
                self.assertEqual("waypoint_hits" in result["summary"], mode == "waypoint")
                other = "velocity" if mode == "waypoint" else "waypoint"
                with self.assertRaises(SystemExit), redirect_stderr(StringIO()) as err:
                    report("--checkpoint", str(path), "--command-mode", other)
                self.assertIn("differs from checkpoint", err.getvalue())
