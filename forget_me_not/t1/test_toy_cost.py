"""Geometry, contact and cross-backend checks for the toy avoidance reward."""
import importlib.util
import unittest

import numpy as np
import torch

from . import challenges, lab_task


def case(x, y=0., *, leg=0, bottom=0., top=.05, heading=(1., 0.), direction=1,
         events=0, peak=0., first=False):
    soles = np.array([[2., 1., .022], [2., -1., .022], [-2., 1., .07], [-2., -1., .07]])
    soles[leg] = (0., 0., soles[leg, 2]+bottom)
    boxes = np.array([[x, y, .035, .03, top]])
    return challenges.toy_cost(np, soles, boxes, events, peak, first, heading=heading, direction=direction)


class ToyCostTests(unittest.TestCase):
    def test_preview_precedes_proximity_and_follows_travel(self):
        # Front sphere radius 22 mm + toy half length 35 mm + 80 mm free.
        x = .022 + .035 + .080
        forward = case(x)
        self.assertEqual(forward["toy_near_cost"], 0.)
        self.assertAlmostEqual(forward["toy_lookahead_cost"], .25)
        self.assertEqual(forward["toy_contact_cost"], 0.)
        self.assertEqual(forward, case(-x, direction=-1))
        for kwargs in (dict(direction=-1), dict(direction=0), dict(heading=None), dict(direction=None)):
            self.assertEqual(sum(case(x, **kwargs).values()), 0.)
        self.assertEqual(sum(case(x+.05).values()), 0.)
        self.assertEqual(sum(case(x, top=-1.).values()), 0.)
        self.assertAlmostEqual(sum(case(.04).values()), .75)
        costs = [sum(case(pos).values()) for pos in np.linspace(0., .20, 101)]
        self.assertLessEqual(max(np.diff(costs)), 1.e-7)

    def test_clearance_and_lateral_taper(self):
        for x in (.04, .137):
            self.assertGreater(sum(case(x).values()), sum(case(x, bottom=.056).values()))
            self.assertGreater(sum(case(x, bottom=.056).values()), 0.)
            for bottom in (.063, .2):
                self.assertEqual(sum(case(x, bottom=bottom).values()), 0.)
            costs = [sum(case(x, y).values()) for y in (0., .06, .08, .11)]
            self.assertTrue(all(a > b for a, b in zip(costs, costs[1:])))
            self.assertEqual(costs[-1], 0.)

    def test_rear_wheel_orientation_and_rotation_equivariance(self):
        # A wheel long axis overlaps at 100 mm, its short axis is clear.
        self.assertAlmostEqual(sum(case(.10, leg=2, direction=0).values()), .75)
        self.assertEqual(sum(case(.10, leg=2, heading=(0., .8), direction=0).values()), 0.)
        self.assertAlmostEqual(sum(case(0., .095, leg=2, heading=(0., 1.)).values()), .75)
        self.assertEqual(sum(case(0., .095, leg=2).values()), 0.)
        east = case(.185, leg=2)
        north = case(0., .180, leg=2, heading=(0., .8))
        self.assertAlmostEqual(east["toy_lookahead_cost"], north["toy_lookahead_cost"])
        self.assertGreater(north["toy_lookahead_cost"], 0.)

    def test_dense_fields_bounded_and_contact_costs_separate(self):
        soles = np.array([[0., 0., .022]]*2 + [[0., 0., .07]]*2)
        box = np.array([[0., 0., .035, .03, .05]])
        one = challenges.toy_cost(np, soles, box, 0, 0.)
        many = challenges.toy_cost(np, soles, np.tile(box, (96, 1)), 0, 0.)
        self.assertEqual(one, many)
        self.assertGreater(sum(one.values()), .75)
        self.assertLess(sum(one.values()), 1.6)
        self.assertEqual(case(1., peak=.5)["toy_contact_cost"], 0.)
        sustained = case(1., peak=60.)["toy_contact_cost"]
        self.assertGreater(sustained, 0.)
        self.assertEqual(case(1., peak=60., events=2, first=True)["toy_contact_cost"], sustained + 8 + 15)
        self.assertEqual(case(1., peak=120.), case(1., peak=2000.))

    @staticmethod
    def batch():
        rng = np.random.default_rng(918)
        boxes = np.stack([challenges.layout("toys", rng, d, .5) for d in (0., .1, .7, 1.)])
        soles = rng.uniform([.9, -.55, .02], [3.5, .55, .12], (4, 4, 3))
        heading = np.array([[1., 0.], [0., -.75], [.56, .62], [-.99, -.15]])
        return (soles.astype(np.float32), boxes.astype(np.float32), np.array([0, 2, 0, 1], np.int32),
                np.array([0., 2., 75., 299.], np.float32), np.array([False, True, False, False]),
                heading.astype(np.float32), np.array([1, -1, 0, 1], np.int32))

    def assert_batch(self, fn):
        args = self.batch()
        expected = challenges.toy_cost(np, *args[:5], heading=args[5], direction=args[6])
        actual = fn(*args)
        self.assertEqual(actual.keys(), expected.keys())
        for k, v in actual.items():
            self.assertEqual(v.shape, (4,))
            np.testing.assert_allclose(np.asarray(v), expected[k], atol=1.e-6)
            for row, scalar in enumerate(v):
                inputs = [a[row] for a in args]
                single = challenges.toy_cost(np, *inputs[:5], heading=inputs[5], direction=inputs[6])
                self.assertAlmostEqual(float(scalar), float(single[k]), places=5)

    def test_torch_parity(self):
        ops = lab_task._TorchOps("cpu")
        def score(*args):
            *obs, heading, direction = map(torch.as_tensor, args)
            return challenges.toy_cost(ops, *obs, heading=heading, direction=direction)
        self.assert_batch(score)

    @unittest.skipUnless(importlib.util.find_spec("jax"), "Optional JAX environment")
    def test_jit_parity(self):
        import jax
        import jax.numpy as jnp
        @jax.jit
        def score(*args):
            *obs, heading, direction = args
            return challenges.toy_cost(jnp, *obs, heading=heading, direction=direction)
        self.assert_batch(score)

    def test_bonus_never_offset_first_hit_or_repeat_on_timeout(self):
        soles = np.zeros((4, 3))
        boxes = np.array([[1., 0., .03, .03, .05]])

        def score(total, gate=0., arrived=False, first=False):
            return challenges.toy_reward(np, soles, boxes, int(first), 60.*first, first,
                                         np.array([1., 0.]), 0, total, arrived, gate)

        self.assertEqual(score(0, gate=4.)[0], 3.)
        self.assertEqual(score(1, gate=4.)[0], 0.)
        self.assertEqual(score(0, gate=-8.)[0], 0.)
        self.assertEqual(score(0)[0], 0.)
        self.assertEqual(score(0, arrived=True)[0], 64.)
        self.assertEqual(score(1, arrived=True)[0], 0.)
        hit, terms = score(1, gate=4., first=True)
        self.assertEqual(terms["toy_clean_gate"], 0.)
        self.assertEqual(hit, -20.5)
