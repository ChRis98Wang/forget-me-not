"""Route deadlines, progress, exclusive gates, clean landings and adaptive gait."""
import importlib.util
import unittest

import numpy as np
import torch

from . import challenges as ch, gait, stair_speed, waypoint
from .env import T1Env
from .inference import T1Controller
from .policy import T1Policy
from .test_inference import _tick
from .train import Stream, collect


class RouteRewardTests(unittest.TestCase):
    def test_travel_stall_and_legal_hold(self):
        v = np.array([[.2, 0.], [0., 0.], [-.1, 0.], [0., 0.], [.16, 0.]])
        r = ch.progress_reward(np, np.array([1., 0., -.5, 0., 0.]), np.arange(5) >= 3, v)
        np.testing.assert_allclose(r[[0, 1, 3, 4]], [.45, -1.25, 0., -.75])
        self.assertLess(r[2], r[1])
        path = waypoint.make_path("flat", 2., None, None)
        for stage, index, sign in ((0, 1, 1), (2, 0, -1)):
            before = path[index] - [.3*sign, 0.]
            def score(speed):
                vel = np.array([speed*sign, 0.])
                motion, _, _, shaping = waypoint.tracking(
                    np, path, index, stage, before, before+vel*gait.DT, np.eye(3), vel, .2, challenge=True)
                return 1.4*motion + shaping
            self.assertGreater(score(.2), score(0.)+2.)
            self.assertGreater(score(0.), score(-.1))
            cmd = np.array([.2*sign, 0., 0.])
            # No progress credit for high instantaneous velocity without displacement.
            _, shaping, _ = stair_speed.tracking(np, cmd, np.eye(3), np.r_[cmd[:2], np.zeros(4)], travel_vx=0.)
            self.assertAlmostEqual(shaping, -1.25)

    def test_gate_priority_and_no_repeated_dwell_bonus(self):
        def reward(stage, after, hit=False, home=False, failed=False, timeout=False):
            m = ch.route_events(np, stage, after, hit, home, failed, timeout, 0., np.zeros(6), np.eye(3))
            return m["gate_reward"]
        self.assertEqual(reward(0, 0, True), 4.)
        self.assertEqual(reward(2, 2, True), 4.)
        self.assertEqual(reward(0, 1, True), 8.)
        self.assertEqual(reward(0, 2, True), 8.)
        self.assertEqual(reward(1, 1), 0.)
        self.assertEqual(reward(1, 2), 6.)
        self.assertEqual(reward(2, 2, True, home=True), 0.)
        self.assertEqual(reward(0, 1, True, failed=True), 0.)
        self.assertEqual(reward(0, 1, True, timeout=True), -8.)

    def test_toy_first_hit_and_foot_clearance(self):
        boxes = np.array([[0., 0., .035, .03, .065]])
        soles = np.array([[0., 0., .022+.065+.013], [1., 0., .022], [1., 1., .07], [1., -1., .07]])
        self.assertEqual(ch.toy_cost(np, soles, boxes, 0, 0.)["toy_near_cost"], 0.)
        soles[0, 2] -= .01
        self.assertGreater(ch.toy_cost(np, soles, boxes, 0, 0.)["toy_near_cost"], 0.)
        impact = ch.toy_cost(np, soles, boxes, 2, 65.)["toy_contact_cost"]
        self.assertAlmostEqual(ch.toy_cost(np, soles, boxes, 2, 65., True)["toy_contact_cost"] - impact, 15.)

    def test_waypoint_cruise_and_controller(self):
        commands = np.array([[.7, 0., 0., 1., 8.], [-.7, 0., 0., 1., 8.], [.1, 0., 0., 1., 8.],
                             [.7, .18, 0., 1., 8.], [.7, 0., 0., 1., 8.], [.7, 0., 0., 1., 0.]])
        gravity = np.array([1., 1., 1., 1., .94, 1.])
        speeds = waypoint.cruise(np, commands, .2, gravity)
        np.testing.assert_allclose(waypoint.gait_speed(np, commands, speeds), [.28, -.24, 1./6, .2, .2, 0.])
        ctrl = T1Controller(T1Policy(command_mode="waypoint"), adaptive_speed=True)
        for i in range(16):
            _tick(ctrl, i*gait.DT, (i-i%5)*gait.DT, command=commands[0])
        self.assertAlmostEqual(ctrl.state.speed, .28)
        # Passing the same option to an external velocity controller must not
        # amplify a supplied joystick command.
        ctrl = T1Controller(T1Policy(), stair_velocity=True, adaptive_speed=True)
        for i in range(18):
            _tick(ctrl, i*gait.DT, (i-i%5)*gait.DT, command=[.2, 0., 0.])
        self.assertAlmostEqual(ctrl.state.speed, .2)

    def test_native_route_deadlines_stop_bootstrap(self):
        for mode in ("waypoint", "velocity"):
            cfg = dict(terrain="toys", command_mode=mode, stair_velocity=mode=="velocity",
                       adaptive_speed=True, difficulty=0.)
            model = T1Policy(command_mode=mode)
            stream = Stream.start(model, 1, cfg, 42)
            self.addCleanup(stream.envs.close)
            env = stream.envs._local.envs[0]
            env.steps = env.max_steps-1
            _, batch = collect(model, stream, 2)
            self.assertTrue(batch["timeout"][0, 0])
            self.assertEqual(batch["gate_reward"][0, 0], -8.)
            self.assertEqual(batch["bootstrap"][0, 0], 0.)
            self.assertAlmostEqual(float(batch["returns"][0, 0]), float(batch["reward"][0, 0]), places=5)

    @unittest.skipUnless(importlib.util.find_spec("mujoco.mjx") and importlib.util.find_spec("warp"),
                         "Optional Warp simulation")
    def test_toy_velocity_warp_deadline_and_mixed_stages(self):
        cfg = dict(terrain="toys", command_mode="velocity", stair_velocity=True, adaptive_speed=True,
                   wait_s=.02, difficulty=0.)
        model = T1Policy()
        stream = Stream.start(model, 3, cfg, 2027, engine="mjx-warp")
        self.addCleanup(stream.envs.close)
        env = stream.envs
        native = T1Env(**cfg, seed=2027)
        np.testing.assert_allclose(stream.obs["command"][0], native.reset()["command"], atol=1.e-6)
        env.data = env.data.replace(qpos=env.data.qpos.at[:2, 0].set(env.task.turn+.02))
        env.state["stage"] = env.state["stage"].at[1].set(1)
        env.state["steps"] = env.state["steps"].at[2].set(int(env.task.limits[0])-1)
        env.state["velocity_cmd"] = env.state["velocity_cmd"].at[1].set(0.)
        _, batch = collect(model, stream, 2)
        np.testing.assert_allclose(batch["gate_reward"][0], [8., 6., -8.])
        self.assertEqual(batch["bootstrap"][0, 2], 0.)
        self.assertTrue(torch.isfinite(batch["reward"]).all())
        self.assertTrue(batch["timeout"][0, 2])
        self.assertEqual(batch["command"][1, 0, 0], 0.)
        self.assertLess(batch["command"][1, 1, 0], 0.)
        self.assertGreater(batch["command"][1, 2, 0], 0.)
        self.assertNotIn("waypoint_hit", batch)
