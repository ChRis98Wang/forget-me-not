"""Geometry, sensors, contact proxies and mixed-level MJX regression tests."""
import importlib.util
import unittest

import numpy as np
import torch

from . import depth, precision, train
from .env import T1Env, _layout
from .policy import T1Policy


def cfg(level):
    return dict(terrain="stones", approach_m=.50, stable=True,
                camera="tof_main", precision_level=level)


class PrecisionTests(unittest.TestCase):
    def test_seeded_level_ten_identical_and_unmodified(self):
        config = cfg(10)
        legacy = dict(config)
        del legacy["precision_level"]
        a, b = T1Env(**legacy, seed=3), T1Env(**config, seed=3)
        old, new = a.reset(), b.reset()
        for key in old:
            np.testing.assert_array_equal(old[key], new[key])
        np.testing.assert_array_equal(a.boxes, b.boxes)
        for _ in range(220):
            _, r0, end, timeout, _ = a.step(np.zeros(12))
            _, r1, _, _, info = b.step(np.zeros(12))
            self.assertEqual(info["support_cost"], 0.)
            self.assertEqual(r0, r1)
            if end or timeout:
                break

    def test_geometry_and_clear_gaps(self):
        for seed in range(24):
            last_area = np.inf
            for level in range(11, 21):
                boxes = _layout(np.random.default_rng(seed), 1., .50, level)
                pads, tiles = boxes[:2], boxes[2:]
                self.assertEqual(len(tiles), 2 * min(9, level-5))
                self.assertEqual(precision.padded(boxes).shape, (20, 5))
                self.assertTrue((np.abs(tiles[:, 4]) <= .02).all())
                area = np.prod(tiles[0, 2:4])
                self.assertLess(area, last_area)
                last_area = area
                for side in range(2):
                    lane = tiles[side::2]
                    x0, x1 = lane[:, 0] - lane[:, 2], lane[:, 0] + lane[:, 2]
                    self.assertGreater(x0[0], pads[0, 0]+pads[0, 2])
                    self.assertLess(x1[-1], pads[1, 0]-pads[1, 2])
                    self.assertTrue((x0[1:] > x1[:-1]).all())
                    self.assertTrue((np.abs(lane[:, 1]) > lane[:, 3]).all())
            np.testing.assert_allclose(tiles[:, 2:4]*2, .054)
        for bad in (9, 21, 10.5):
            with self.assertRaises(ValueError):
                T1Env(**cfg(bad))

    def test_first_pair_visible_at_smallest_size(self):
        rays, lengths = depth._rays(7.5)
        for seed in range(12):
            env = T1Env(**cfg(20), seed=seed)
            obs = env.reset()
            rotation = env.data.xmat[env._base].reshape(3, 3)
            local = env.mount + rays * (lengths * obs["depth"].ravel())[:, None]
            hits = env.data.qpos[:3] + local @ rotation.T
            for box in env.boxes[2:4]:
                inside = (np.abs(hits[:, :2] - box[:2]) <= box[2:4]).all(axis=-1)
                self.assertTrue((inside & (np.abs(hits[:, 2] - box[4]) < 1.e-5)).any())

    def test_foot_and_wheel_margins(self):
        boxes = _layout(np.random.default_rng(5), 1., .50, 20)
        xy = boxes[[3, 2, 5, 4]][:, [0, 1, 4]]
        xy[:, 2] += [.022, .022, .07, .07]
        on = np.ones(4, bool)
        def score(level=20, prior=~on, stance=on, contacts=on):
            return precision.score(np, boxes, xy, stance, contacts, prior, level, True)

        self.assertEqual(score()["support_cost"], 0.)
        # Front ±5 mm, rear ±12 mm lateral tolerance.
        xy[:, 1] += [.005, .006, -.012, -.013]
        result = score()
        for group in ("front", "rear"):
            self.assertEqual(result[group + "_landings"], 2)
            self.assertEqual(result[group + "_fits"], 1)
            self.assertEqual(score(prior=on)[group + "_landings"], 0)
        self.assertGreater(result["support_cost"], 0.)
        self.assertEqual(score(level=10)["support_cost"], 0.)
        self.assertAlmostEqual(score(level=11)["support_cost"], result["support_cost"] / 5)
        self.assertEqual(score(stance=~on, contacts=~on)["support_cost"], 0.)
        xy[:, 2] -= .025
        self.assertEqual(score()["front_fits"], 0)
        xy[:, 0] = 0.
        self.assertFalse(any(score().values()))

    def test_native_training_logs(self):
        torch.manual_seed(42)
        policy = T1Policy()
        stream = train.Stream.start(policy, 2, cfg(20), 42)
        self.addCleanup(stream.envs.close)
        initial, batch = train.collect(policy, stream, 6, compact=True)
        stats = train.update(policy, train.make_optimizer(policy, 3.e-5), initial, batch, 1, packed=True)
        self.assertEqual(stats["front_landings"], 0.)
        self.assertNotIn("front_fit_rate", stats)
        self.assertTrue(np.isfinite(list(stats.values())).all())


@unittest.skipUnless(importlib.util.find_spec("mujoco.mjx") and importlib.util.find_spec("warp"),
                     "Optional MJX-Warp environment")
class PrecisionWarp(unittest.TestCase):
    def test_scoring_numpy_jax_agree(self):
        import jax
        import jax.numpy as jnp
        levels = np.array([10, 11, 14, 20])
        boxes = np.stack([precision.padded(_layout(np.random.default_rng(42), 1., .5, int(level)))
                          for level in levels]).astype(np.float32)
        soles = boxes[:, [3, 2, 5, 4]][:, :, [0, 1, 4]].copy()
        soles[..., 1] += [.009, .0, .07, .006]
        soles[..., 2] += [.022, .022, .07, .07]
        on = np.ones((4, 4), bool)
        args = (boxes, soles, on, on, ~on, levels, np.ones(4, bool))
        actual = jax.jit(lambda *a: precision.score(jnp, *a))(*args)
        for k, v in precision.score(np, *args).items():
            np.testing.assert_allclose(actual[k], v, atol=1.e-6)
        self.assertGreater(float(actual["support_cost"][-1]), 0.)

    def test_mixed_reset_and_ppo(self):
        torch.manual_seed(42)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        policy = T1Policy().to(device)
        stream = train.Stream.start(policy, 2, cfg(10), 42, engine="mjx-warp")
        env = stream.envs
        self.addCleanup(env.close)
        for i in range(2):
            ref = T1Env(seed=42+i, **cfg(10))
            obs = ref.reset()
            np.testing.assert_allclose(stream.obs["depth"][i].cpu(), obs["depth"], atol=2.e-5)
            np.testing.assert_allclose(env.layouts[i, :12], ref.boxes, atol=1.e-6)
        # Trigger a real cutoff so all layers (physics, policy, tracker) reset together.
        env.state["steps"] = env.state["steps"].at[0].set(int(env.task.limits[1]) - 1)
        stream.tracker.config.update(cfg(20))
        initial, batch = train.collect(policy, stream, 7, compact=True)
        self.assertTrue(batch["timeout"][0, 0])
        np.testing.assert_array_equal(np.asarray(env.state["level"]), [20, 10])
        np.testing.assert_allclose(env.layouts[0, 2:, 2:4]*2, .054)
        self.assertEqual(env.state["last_contacts"].dtype, np.dtype(bool))
        ref = T1Env(seed=42, **cfg(10))
        ref.reset()
        ref.precision_level = 20
        obs = ref.reset()
        np.testing.assert_allclose(env.layouts[0], ref.boxes, atol=1.e-6)
        np.testing.assert_allclose(batch["depth_frames"][1, 0].cpu(), obs["depth"], atol=3.e-5)
        stats = train.update(policy, train.make_optimizer(policy, 3.e-5), initial, batch, 1, packed=True)
        self.assertEqual(stats["numeric_reset"], 0.)
        self.assertEqual(stats["support_cost"], 0.)
        self.assertTrue(np.isfinite(list(stats.values())).all())
