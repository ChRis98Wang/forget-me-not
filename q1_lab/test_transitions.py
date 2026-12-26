"""Construct controlled states to check task semantics through actual Gym steps.

These are predicate tests. They are deliberately not demonstrations of walking.
"""
import os
import unittest

import gymnasium as gym
import torch

from q1_core.contract import Camera, JOINTS, action_target
from . import IDS, make_cfg
from .family import FAMILY


@unittest.skipUnless(os.environ.get("Q1_MODEL") and os.environ.get("CUDA_VISIBLE_DEVICES") == "",
                     "set Q1_MODEL and hide CUDA to run native transition tests")
class Transitions(unittest.TestCase):
    def env(self, name, dr=False, level=1):
        from isaaclab.app import launch_simulation

        cfg = make_cfg(name, num_envs=4, device="cpu", dr=dr, seed=36, level=level,
                       split=1, variants=1, camera=Camera(width=48, height=32))
        self.enterContext(launch_simulation(cfg, launcher_args={"device": "cpu", "device_explicit": True}))
        wrapper = gym.make(IDS[name], cfg=cfg)
        self.addCleanup(wrapper.close)
        self.sim = wrapper.unwrapped
        self.obs, _ = self.sim.reset()
        self.b = self.sim.command_manager.get_term("route").batch
        self.zero = torch.zeros(4, len(JOINTS))
        return self.b

    def place(self, xy, z, *, fallen=False):
        b = self.b
        root = b.robot.data.default_root_pose.torch.clone()
        root[:, :3] += b.origin
        root[:, :2] += xy
        root[:, 2] += z
        if fallen:
            root[-1, 3:] = torch.tensor([1., 0., 0., 0.])
            root[-1, 2] += .6
        b.robot.write_root_pose_to_sim_index(root_pose=root, env_ids=b.ids)
        self.sim.scene.write_data_to_sim()
        self.sim.sim.forward()
        b.previous[:, :2] = xy

    def test_finish_walk_incomplete_fall_and_partial_reset(self):
        b = self.env("flat")
        xy = b.bank.route[b.lane, 0].clone()
        xy[2] = 0.
        self.place(xy, 0., fallen=True)
        # Two equally steady goal poses. Only the first has completed gait cycles.
        b.objective.hold[:2] = 49
        b.objective.cycles[0] = 1
        _, _, term, trunc, extras = self.sim.step(self.zero)
        self.assertFalse(trunc.any())
        self.assertEqual(term.tolist(), [True, True, False, True])
        self.assertEqual(extras["metrics"]["success"].tolist(), [True, False, False, False])
        self.assertTrue(extras["metrics"]["incomplete"][1])
        self.assertTrue(extras["metrics"]["fell"][3])
        self.assertEqual(b.tick.tolist(), [0, 0, 1, 0])
        self.assertFalse(b.objective.cycles.any())

    def test_sensor_taps_and_dynamics_are_per_world(self):
        b = self.env("flat", dr=True)
        self.assertTrue(((b.dynamics.mass >= 13.92) & (b.dynamics.mass <= 19.92)).all())
        self.assertTrue(((b.dynamics.friction >= .30) & (b.dynamics.friction <= 1.50)).all())
        pd = b.robot.actuators["body"]
        for actual, nominal, low, high in (
            (pd.stiffness, b.dynamics._kp, .8, 1.2),
            (pd.damping, b.dynamics._kd, .8, 1.2),
            (pd.actuator_effort_limit, b.dynamics._limit, .75, 1.),
        ):
            ratio = actual / nominal
            self.assertTrue(((ratio >= low) & (ratio <= high)).all())
            self.assertTrue((ratio != 1.).any())
        torch.testing.assert_close(pd.actuator_effort_limit, b.robot.data.joint_effort_limits.torch)
        before = b.dynamics.mass.clone()
        before_kp = pd.stiffness.clone()
        self.sim.reset(env_ids=torch.tensor([0, 2]))
        self.assertEqual((b.dynamics.mass == before).tolist(), [False, True, False, True])
        self.assertEqual((before_kp == pd.stiffness).all(1).tolist(), [False, True, False, True])
        self.assertTrue(((b.sensors.delays >= 0) & (b.sensors.delays <= 2)).all())
        # Check the independent taps and optical exposure timestamp, including startup.
        dt = b.sensors.delays.clone()
        for tick in range(1, 9):
            obs, _, terminated, truncated, _ = self.sim.step(self.zero)
            self.assertFalse((terminated | truncated).any())
            p = obs["policy"]
            for i, (key, part) in enumerate((("imu", slice(6)), ("q", slice(6, 28)), ("dq", slice(28, 50)))):
                idx = (tick - dt[:, i]).clamp_min(0) % 3
                torch.testing.assert_close(p[key], b.sensors.history[b.ids, idx, part])
            exposed = (tick - dt[:, 3]).clamp_min(0) // 5 * 5
            torch.testing.assert_close(p["age"][:, 0], .02 * (tick - exposed).float())

    @unittest.skipUnless(FAMILY == "fmn", "FMN-specific platform and return tasks")
    def test_summit_requires_both_feet_body_and_dwell(self):
        b = self.env("climb", level=4)
        xy = b.bank.route[b.lane, 0].clone()
        xy[1, 0] = b.bank.tiles[b.lane[1], 0, 0] + .058
        xy[3] = 0.
        self.place(xy, torch.tensor([.5, .5, .5, 0.]))
        b.objective.hold[:] = b.objective.summit[:] = torch.tensor([49, 49, 48, 49])
        _, _, _, _, extras = self.sim.step(self.zero)
        self.assertEqual(extras["metrics"]["success"].tolist(), [True, False, False, False])
        self.assertEqual(extras["metrics"]["summit"].tolist(), [True, False, False, False])
        action = torch.linspace(-1, 1, 88).reshape(4, 22)
        targets = b.begin(action)
        for row, target in zip(action, targets):
            torch.testing.assert_close(target, torch.tensor(action_target(row.numpy(), "climb")), atol=1e-5, rtol=0)

    @unittest.skipUnless(FAMILY == "fmn", "FMN-specific blind return")
    def test_occlusion_is_local_and_age_continues(self):
        b = self.env("round_trip")
        b.guide.returning[1] = True
        for _ in range(6):
            p = self.sim.step(self.zero)[0]["policy"]
        self.assertFalse(p["depth"][1].any())
        self.assertFalse(p["valid"][1, 0])
        self.assertAlmostEqual(float(p["age"][1, 0]), .12)
        self.assertTrue(p["depth"][2].any())
        self.assertAlmostEqual(float(p["age"][2, 0]), .02)
