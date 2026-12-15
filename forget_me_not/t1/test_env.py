"""Physical and interface regressions. No training or GPU needed."""
import unittest

import numpy as np

from forget_me_not.t1 import depth, gait
from forget_me_not.t1.env import T1Env

ZERO = np.zeros(12, dtype=np.float32)


class T1GaitTests(unittest.TestCase):
    def test_diagonal_support_and_duty(self):
        states = [gait.GaitState((i + 0.5) / 1000, 0.2) for i in range(1000)]
        support = np.stack([gait.clock(s)[0] for s in states])
        np.testing.assert_allclose(support.mean(axis=0), 0.6)
        np.testing.assert_array_equal(support[:, 0], support[:, 3])
        np.testing.assert_array_equal(support[:, 1], support[:, 2])
        np.testing.assert_array_equal(support[:, 0], np.roll(support[:, 1], 500))
        self.assertTrue((support.sum(axis=1) >= 2).all())
        np.testing.assert_allclose(gait.clock(gait.GaitState(0.25, 0.2))[1], [.079, 0, 0, .079])

    def test_ramp_rest_reverse_and_wrap(self):
        s = gait.GaitState(0.99, 0.2)
        s = gait.advance(s, 0.2)
        self.assertAlmostEqual(s.phase, 0.023)
        for _ in range(10):
            s = gait.advance(s, 0.0)
        self.assertEqual(s.speed, 0)
        self.assertEqual(s, gait.advance(s, 0.0))
        self.assertTrue(gait.clock(s)[0].all())
        np.testing.assert_array_equal(gait.targets(s, ZERO), gait.HOME)
        rev = gait.advance(s, -0.2)
        self.assertLess(rev.speed, 0)
        self.assertNotEqual(rev.phase, s.phase)
        self.assertFalse(np.allclose(gait.reference(rev), gait.reference(gait.advance(s, 0.2))))

    def test_targets_and_faults(self):
        for invalid in (np.zeros(14), np.ones((1, 12)), ZERO + np.nan):
            with self.assertRaises(ValueError):
                gait.targets(gait.GaitState(), invalid)
        for sign in (-1, 1):
            s = gait.GaitState(0.25, sign * 0.4)
            angle = gait.targets(s, np.full(12, sign * 10))
            self.assertTrue((angle >= gait.LIMITS[:, 0]).all())
            self.assertTrue((angle <= gait.LIMITS[:, 1]).all())
            np.testing.assert_array_equal(angle, gait.targets(s, np.full(12, sign)))


class T1EnvTests(unittest.TestCase):
    def test_front_window_sees_both_first_stones(self):
        # Reproject real MuJoCo hits at the home pose onto the first tile tops.
        rays, lengths = depth._rays(7.5)
        for seed in range(8):
            env = T1Env(terrain="stones", seed=seed, camera="tof_main", approach_m=.50)
            obs = env.reset()
            origin = obs["pose"][:3] + (.286, 0., -.014)
            points = origin + rays * (lengths * obs["depth"].ravel())[:, None]
            for tile in env.boxes[2:4]:
                inside = (np.abs(points[:, :2] - tile[:2]) < tile[2:4]).all(-1)
                self.assertGreater(np.sum(inside & (np.abs(points[:, 2] - tile[4]) < 1.e-5)), 10)

    def test_custom_mount_does_not_change_clock_or_physics(self):
        a = T1Env(camera="tof_main", mount=list(depth.MOUNT), pitch_deg=depth.PITCH_DEG)
        b = T1Env()
        np.testing.assert_array_equal(a.reset()["depth"], b.reset()["depth"])
        for i in range(1, 6):
            left, right = a.step(ZERO)[0], b.step(ZERO)[0]
            self.assertEqual(left["fresh"], i == 5)
            for key in ("depth", "proprio", "pose"):
                np.testing.assert_array_equal(left[key], right[key])

    def test_robot_and_physics(self):
        env = T1Env()
        obs = env.reset()
        m = env.model
        self.assertEqual((m.nu, m.nq, m.nv), (12, 21, 20))
        self.assertEqual(tuple(m.joint(int(i)).name for i in m.actuator_trnid[:, 0]),
                         tuple(name + "_Joint" for name in gait.MOTORS))
        np.testing.assert_array_equal(env._q - 7, [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12])
        np.testing.assert_allclose(m.dof_damping[[6 + 9, 6 + 13]], 0.5)
        np.testing.assert_array_equal(obs["proprio"][3:6], [0, 0, -1])
        np.testing.assert_array_equal(obs["proprio"][-2:], [0, 1])
        np.testing.assert_array_equal(obs["height"], np.zeros(81))
        obs, reward, done, timeout, info = env.step(ZERO)
        self.assertAlmostEqual(env.data.time, 0.02)
        self.assertFalse(done or timeout)
        self.assertTrue(np.isfinite(reward))
        self.assertTrue(info["contacts"].all())
        self.assertEqual(info["gait_match"], 1)
        self.assertEqual(env.state.phase, 1.65 * 0.02)
        phase = 2 * np.pi * env.state.phase
        np.testing.assert_allclose(obs["proprio"][-2:], [np.sin(phase), np.cos(phase)])

    def test_depth_cadence_and_per_env_reset(self):
        a = T1Env(terrain="stones", seed=123)
        b = T1Env(terrain="stones", seed=123)
        initial = a.reset()
        np.testing.assert_array_equal(initial["depth"], b.reset()["depth"])
        self.assertTrue(initial["fresh"])
        for name, shape in dict(proprio=(44,), command=(3,), velocity=(3,), pose=(4,),
                                depth=(42, 72), height=(81,)).items():
            self.assertEqual(initial[name].shape, shape)
            self.assertEqual(initial[name].dtype, np.float32)
            self.assertTrue(np.isfinite(initial[name]).all())
        for i in range(1, 7):
            if i == 3:
                self.assertFalse(np.array_equal(b.reset()["depth"], initial["depth"]))
            ao, bo = a.step(ZERO)[0], b.step(ZERO)[0]
            self.assertEqual(ao["fresh"], i % 5 == 0)
            self.assertEqual(bo["fresh"], (i if i < 3 else i - 2) % 5 == 0)
            if i < 5:
                np.testing.assert_array_equal(initial["depth"], ao["depth"])
            if i == 5:
                self.assertFalse(np.array_equal(initial["depth"], ao["depth"]))

    def test_timeout_and_fall_are_distinct(self):
        env = T1Env()
        env.reset()
        env.max_steps = 1
        _, _, terminated, truncated, info = env.step(ZERO)
        self.assertFalse(terminated or info["success"])
        self.assertTrue(truncated)
        with self.assertRaises(RuntimeError):
            env.step(ZERO)
        env.reset()
        env.data.qpos[3:7] = [0, 1, 0, 0]
        _, _, terminated, truncated, info = env.step(ZERO)
        self.assertTrue(terminated and info["fall"])
        self.assertFalse(truncated or info["success"])

    def test_flat_round_trip_uses_real_dynamics(self):
        env = T1Env(wait_s=1.0)
        obs = env.reset()
        commands, matches = [], []
        for _ in range(env.max_steps):
            commands.append(obs["command"][0])
            obs, _, terminated, truncated, info = env.step(ZERO)
            matches.append(info["gait_match"])
            if terminated or truncated:
                break
        self.assertTrue(info["success"] and terminated and not truncated)
        self.assertEqual(np.count_nonzero(np.array(commands) == 0), 50)
        self.assertGreater(commands[0], 0)
        self.assertLess(commands[-1], 0)
        self.assertGreater(np.mean(matches), 0.8)
        self.assertEqual(info["progress"], 1.0)
        self.assertLessEqual(abs(obs["pose"][0]), 0.08)
