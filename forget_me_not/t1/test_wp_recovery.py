"""Regression checks for sideways waypoint recovery and its deployment contract."""
import importlib.util
import unittest

import numpy as np
import torch

from . import gait, waypoint as wp
from .inference import T1Controller
from .policy import T1Policy
from .test_inference import _tick


def _cases():
    # All rows are longitudinally stopped except the last. Include nonzero
    # world heading to verify the projection uses the command frame.
    yaw = np.array([.7, -.4, 0., 0., .7, 0.])
    goal = np.array([[0., .17], [0., -.16], [0., .12], [0., .18], [0., 0.], [-.4, .18]])
    return wp.encode(np, np.zeros_like(goal), yaw, goal, np.zeros(6), np.array([1, 1, 1, 0, 1, 1]))


class RecoveryTests(unittest.TestCase):
    def test_local_inputs_and_no_false_forward_drive(self):
        cmd = _cases()
        np.testing.assert_array_equal(wp.recovery(np, cmd), [True, True, False, False, True, False])
        np.testing.assert_allclose(wp.gait_speed(np, cmd, .2), [0., 0., 0., 0., 0., -.2], atol=1.e-7)
        state = gait.GaitState(.25, 0., recovery=True)
        support, clearance, _ = gait.clock(state)
        np.testing.assert_array_equal(support, [False, True, True, False])
        np.testing.assert_allclose(clearance, [.079*gait.RECOVERY_LIFT, 0., 0., .079*gait.RECOVERY_LIFT])
        q = gait.reference(state).reshape(4, 3)
        # Recover foot X from the reference. Pure in-place lift has no stride
        # and no forward-walking center bias.
        x = -gait._THIGH*np.sin(q[:, 1]) - gait._SHANK*np.sin(q[:, 1] + q[:, 2] + gait._BIAS)
        np.testing.assert_allclose(x, gait._X, atol=1.e-7)

    def test_controller_recovery_and_stop(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        controller = T1Controller(T1Policy(command_mode="waypoint"))
        for i in range(8):
            _tick(controller, i*gait.DT, 0., command=_cases()[0])
        phase = controller.state.phase
        self.assertAlmostEqual(phase, 8*1.65*gait.DT)
        self.assertTrue(controller.state.recovery)
        self.assertEqual(controller.state.speed, 0.)
        _tick(controller, 8*gait.DT, command=_cases()[2])
        self.assertFalse(controller.state.recovery)
        self.assertEqual(controller.state.phase, phase)
        np.testing.assert_array_equal(gait.reference(controller.state), gait.HOME)

    def test_stationary_miss_loses_to_recovery_for_each_stage(self):
        path = wp.make_path("flat", 2., None, None)
        for stage, index in ((0, 1), (1, 5), (2, 0)):
            for sign in (-1., 1.):
                start = path[index] + [0., sign*.18]
                def score(v):
                    vel = np.array([0., sign*v])
                    motion, cross, heading, shaping = wp.tracking(
                        np, path, index, stage, start, start + vel*gait.DT, np.eye(3), vel, .2)
                    return 1.4*motion - 1.5*cross**2 + .35*heading + shaping

                self.assertGreater(score(-.14), score(0.) + .8)
                self.assertGreater(score(0.), score(.14))
        inside = path[5] + [0., .08]
        motion, _, _, _ = wp.tracking(np, path, 5, 1, inside, inside, np.eye(3), np.zeros(2), .2)
        self.assertAlmostEqual(motion, 1.)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "Optional JAX environment")
    def test_batch_parity(self):
        import jax
        import jax.numpy as jnp

        cmd = _cases()
        np.testing.assert_array_equal(jax.jit(lambda c: wp.recovery(jnp, c))(cmd), wp.recovery(np, cmd))
        path = np.stack([wp.make_path("flat", 2., None, None)]*4)
        ids = np.array([1, 5, 0, 5])
        stages = np.array([0, 1, 2, 1])
        xy = path[np.arange(4), ids] + np.array([[0., .18], [0., .2], [.01, -.18], [0., .02]])
        v = np.array([[0., -.14], [0., 0.], [0., .10], [0., 0.]])
        args = (path, ids, stages, xy, xy + gait.DT*v, np.tile(np.eye(3), (4, 1, 1)), v, .2)
        result = jax.jit(lambda *a: wp.tracking(jnp, *a))(*args)
        np.testing.assert_allclose(result, wp.tracking(np, *args), atol=2.e-5)
