"""Tilt- and steering-dependent speed bonuses for direct stair training."""
import importlib.util
import unittest

import numpy as np

from . import stair_speed as speed


class DirectAdaptiveTests(unittest.TestCase):
    def test_stage_ramp_caps_and_stop(self):
        program = speed.sample(None, .2, fixed=True)
        for stage, expected in ((0, [.20, .30, .40]), (1, [0., 0., 0.]), (2, [-.20, -.25, -.30])):
            values = [speed.command(np, program, stage, t, adaptive=True)[0] for t in (0, 25, 50)]
            np.testing.assert_allclose(values, expected)
            self.assertEqual(values[0], speed.command(np, program, stage, 0)[0])
        for base, out, back in ((.10, .10, -.10), (.14, .14, -.14), (.17, .285, -.235),
                                (.26, .40, -.30), (.35, .40, -.30), (.45, .40, -.30)):
            program[:, 0] = base
            for stage, vx in enumerate((out, 0., back)):
                cmd = speed.command(np, program, stage, speed.BLOCK, adaptive=True)
                np.testing.assert_allclose(cmd, [vx, 0., 0.])

    def test_hard_caps_and_fixed_mode_bypass(self):
        program = speed.sample(None, .2, fixed=True)
        for stage, sign in ((0, 1.), (2, -1.)):
            for cap in (.50, .65):
                cmd = speed.command(np, program, stage, 60, adaptive=True, forward_cap=cap, reverse_cap=cap)
                np.testing.assert_allclose(cmd, [.50*sign, 0., 0.])
        program[:, 0] = .35
        caps = dict(forward_cap=.31, reverse_cap=.24)
        for stage, cap in ((0, .31), (2, -.24)):
            for tick, upright in ((0, 1.), (60, .9), (60, 1.)):
                cmd = speed.command(np, program, stage, tick, adaptive=True, upright=upright, **caps)
                np.testing.assert_allclose(cmd, [cap, 0., 0.])
                fixed = speed.command(np, program, stage, tick, adaptive=False, upright=upright, **caps)
                np.testing.assert_allclose(fixed, [.35*(1-stage), 0., 0.])

    def test_tilt_and_steering_gate_only_the_bonus(self):
        upright = np.cos(np.deg2rad([0., 4., 8., 12., 25.]))
        gain = speed.upright_gain(np, upright)
        np.testing.assert_allclose(gain[[0, 1, 3, 4]], [1., 1., 0., 0.])
        self.assertTrue(0. < gain[2] < 1.)
        program = speed.sample(None, .2, fixed=True)
        for vy, wz, expected in ((0., 0., .40), (-.0225, .03, .30), (0., -.075, .30),
                                 (0., -.17, .2), (.05, 0., .2)):
            program[:, 1:] = (vy, wz)
            for t in (60, 90):  # Opposite lateral/yaw signs, same speed.
                plain = speed.command(np, program, 0, t, upright=0.)
                np.testing.assert_array_equal(plain, program[0] * np.array([1, -1, -1] if t == 60 else [1]*3))
                boosted = speed.command(np, program, 0, t, adaptive=True)
                self.assertAlmostEqual(float(boosted[0]), expected)
                np.testing.assert_array_equal(boosted[1:], plain[1:])
                tilted = speed.command(np, program, 0, t, adaptive=True, upright=upright[-1])
                np.testing.assert_array_equal(tilted, plain)

    def test_rotated_heading_uses_same_boost_and_local_tracking(self):
        program = speed.sample(None, .2, fixed=True)
        for yaw in (0., np.pi/2, -np.pi/3):
            c, s = np.cos(yaw), np.sin(yaw)
            rotation = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
            cmd = speed.command(np, program, 2, 60, adaptive=True, upright=rotation[2, 2])
            np.testing.assert_allclose(cmd, [-.30, 0., 0.])
            qvel = np.array([-.30*c, -.30*s, 0., 0., 0., 0.])
            _, _, errors = speed.tracking(np, cmd, rotation, qvel)
            np.testing.assert_allclose(list(errors.values()), 0., atol=1.e-7)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "Optional MJX environment")
    def test_jit_batch_matches_individual_commands(self):
        import jax
        import jax.numpy as jnp

        programs = np.stack([speed.sample(speed.generator(i), .2) for i in range(24)])
        stages = np.tile([0, 2, 1, 2, 0, 0], 4).astype(np.int32)
        ticks = np.tile([0, 25, 53, 61, 129, 1533], 4).astype(np.int32)
        upright = np.repeat(np.cos(np.deg2rad([0., 7., 12., 15.])), 6).astype(np.float32)
        args = programs, stages, ticks, upright
        for caps in ({}, dict(forward_cap=.50, reverse_cap=.23)):
            expected = [speed.command(np, p, s, t, adaptive=True, upright=u, **caps) for p, s, t, u in zip(*args)]
            actual = jax.jit(lambda p, s, t, u: speed.command(jnp, p, s, t, adaptive=True, upright=u, **caps))(*args)
            self.assertEqual(actual.dtype, np.float32)
            np.testing.assert_allclose(actual, expected, atol=5.e-7)
