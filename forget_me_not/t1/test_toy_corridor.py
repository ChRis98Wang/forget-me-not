"""Toy reward ablations, independent of the policy and of the hardware."""
import importlib.util
import unittest

import numpy as np
import torch

from . import challenges, gait, lab_task, runner, waypoint


def route_score(corridor, remaining, vx, y=0., vy=0., stage=0, cruise=.2):
    path = waypoint.make_path("flat", 5., None, None)
    index = 0 if stage == 2 else 5
    start = path[index] + np.array([-remaining, y])
    v = np.array([vx, vy])
    motion, cross, _, shaping = waypoint.tracking(
        np, path, index, stage, start, start+v*gait.DT, np.eye(3), v, cruise,
        challenge=True, toy_corridor=corridor)
    return 1.4*motion + shaping - 1.5*cross**2


def shift_cost(corridor, direction):
    """40 ticks with 0.10 m/s lateral motion vs centered cruise."""
    stage = 0 if direction > 0 else 2
    loss = 0.
    for vy, sign in ((0., 1.), (.10, -1.)):
        dx = direction*.60
        for i in range(40):
            y = i*vy*gait.DT
            cmd = np.array([dx, -y, 0., 1., 30.])
            cruise = waypoint.cruise(np, cmd, .2, 1.)
            loss += sign*route_score(corridor, dx, direction*cruise, y, vy, stage, cruise)
            dx -= direction*cruise*gait.DT
    return loss


class ToyCorridorTests(unittest.TestCase):
    def test_lateral_adjustment_does_not_pay_for_drift(self):
        for sign in (1, -1):
            old, new = shift_cost(False, sign), shift_cost(True, sign)
            self.assertGreater(old, 30.)
            self.assertGreater(new, 0.)
            self.assertLess(new, old / 5.)
        # Outside the corridor and alongside a missed gate, return to the path.
        for dx, vx in ((.6, .2), (.02, 0.)):
            self.assertGreater(route_score(True, dx, vx, .18, -.12), route_score(True, dx, vx, .18, .12))
        # A 16 cm shift must no longer incur a strong cross-track velocity
        # cost, even just before the gate. Only the weak position cost remains.
        for sign, stage in ((1, 0), (-1, 2)):
            for dx in (.60, .28, .15, .09):
                vx = sign*.2*min(dx/.12, 1.)
                center = route_score(True, sign*dx, vx, stage=stage)
                for vy in (-.15, .10, .15):
                    side = route_score(True, sign*dx, vx, .16, vy, stage)
                    self.assertAlmostEqual(center-side, 1.5*(.16+vy*gait.DT)**2, places=5)
        # Valid dwell still rewards remaining quiet, and a missed goal still
        # favors recovery. Sideways motion alone cannot farm route progress.
        self.assertGreater(route_score(True, .05, 0., stage=1),
                           route_score(True, .05, 0., vy=.2, stage=1))
        self.assertLessEqual(route_score(True, .6, 0., vy=.2), route_score(True, .6, 0.))
        self.assertGreater(route_score(True, .02, 0., .18, -.12), route_score(True, .02, 0., .18))

    def test_slowdown_and_travel_both_directions(self):
        for sign, stage in ((1, 0), (-1, 2)):
            def score(corridor, dx, vx):
                return route_score(corridor, sign*dx, sign*vx, stage=stage)
            self.assertLess(score(False, .09, .15), score(False, .09, .20))
            self.assertGreater(score(True, .09, .15), score(True, .09, .20))
            self.assertGreater(score(True, .60, .20), score(True, .60, .25) + .2)
            self.assertGreater(score(True, .60, .20), score(True, .60, 0.) + 1.)
            self.assertEqual(score(True, .60, .20), score(False, .60, .20))

    def test_preview_is_directional_and_preserves_contacts_and_success_premium(self):
        soles = np.array([[0., 0., .022], [1., 1., .022], [1., 1., .07], [1., 1., .07]])
        for stage, radius, leg in ((0, .022, 0), (2, .070, 2)):
            soles[0, :2], soles[2, :2] = 1., 1.
            soles[leg, :2] = 0.
            def score(corridor, gap, count=0, top=.05):
                x = (1-stage)*(radius + .035 + gap)
                box = np.array([[x, 0., .035, .03, top]])
                return challenges.toy_reward(np, soles, box, count, 60.*count, bool(count),
                                             np.array([1., 0.]), stage, count, True, 0.,
                                             toy_corridor=corridor)
            self.assertEqual(score(False, .18)[1]["toy_lookahead_cost"], 0.)
            self.assertAlmostEqual(score(True, .18)[1]["toy_lookahead_cost"], .125)
            self.assertEqual(score(True, .18, top=-1.)[0], 64.)
            for gap in (.25, -.40):
                self.assertEqual(score(True, gap)[0], 64.)
            self.assertEqual(score(True, 0., 1), score(False, 0., 1))
            self.assertLess(score(True, .25, 1)[0], 0.)

    def test_config_defaults_and_legacy_resume(self):
        def config(*flags, checkpoint=None):
            args = runner.parser(True).parse_args(["--device", "cpu", *flags])
            _, _, env, _ = runner.configure(args, checkpoint or {}, True)
            return env.get("toy_corridor", False)
        self.assertTrue(config("--fmn-toys"))
        self.assertFalse(config("--fmn-toys", "--no-toy-corridor"))
        self.assertFalse(config("--waypoint", "--challenge", "toys"))
        self.assertTrue(config("--waypoint", "--challenge", "toys", "--toy-corridor"))
        for mode, terrain in (("--direct-velocity", "toys"), ("--waypoint", "bridge")):
            with self.assertRaisesRegex(ValueError, "toy-corridor"):
                config(mode, "--challenge", terrain, "--toy-corridor")
        src = dict(training=dict(fmn_toys=True), profile="small",
                   env=dict(terrain="toys", command_mode="waypoint", camera="tof_v25", stable=True),
                   curriculum=dict(challenge="toys", stable=True))
        self.assertFalse(config("--fmn-toys", "--resume", "v1.pt", checkpoint=src))
        with self.assertRaisesRegex(ValueError, "init-from"):
            config("--fmn-toys", "--resume", "v1.pt", "--toy-corridor", checkpoint=src)
        self.assertTrue(config("--fmn-toys", "--init-from", "v1.pt", checkpoint=src))

    @staticmethod
    def batch():
        rng = np.random.default_rng(123)
        path = np.stack([waypoint.make_path("toys", 4.15, None, rng) for _ in range(5)])
        idx = np.array([1, 5, 5, 3, 0])
        stage = np.array([0, 0, 1, 2, 2])
        xy = path[np.arange(5), idx] + np.array([[-.5, .08], [-.1, .05], [0., 0.], [.24, .12], [.4, -.04]])
        v = rng.uniform(-.3, .3, (5, 2))
        return (path, idx, stage, xy.astype('f'), (xy+v*gait.DT).astype('f'),
                np.tile(np.eye(3, dtype='f'), (5, 1, 1)), v.astype('f'), np.full(5, .2, 'f'))

    def test_lab_parity(self):
        args = self.batch()
        out = waypoint.tracking(lab_task.xp, *map(torch.as_tensor, args), challenge=True, toy_corridor=True)
        ref = waypoint.tracking(np, *args, challenge=True, toy_corridor=True)
        np.testing.assert_allclose(np.stack(out), np.stack(ref), atol=1.e-4)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "Optional JAX environment")
    def test_mjx_parity(self):
        import jax
        import jax.numpy as jnp
        args = self.batch()
        out = jax.jit(lambda *a: waypoint.tracking(jnp, *a, challenge=True, toy_corridor=True))(*args)
        ref = waypoint.tracking(np, *args, challenge=True, toy_corridor=True)
        np.testing.assert_allclose(np.stack(out), np.stack(ref), atol=1.e-4)
