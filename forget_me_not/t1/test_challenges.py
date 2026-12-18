"""Physical checks for the three challenge terrains."""
import importlib.util
import unittest

import numpy as np
import torch

from . import challenges
from .env import T1Env


class ChallengeGeometry(unittest.TestCase):
    def test_bounds_and_layout(self):
        for name in challenges.TASKS:
            for level in range(11 if name == "toys" else 19):
                boxes = challenges.layout(name, np.random.default_rng(7), level/10, .5)
                boxes = boxes[boxes[:, 4] > 0]
                self.assertGreaterEqual((boxes[:, 0] - boxes[:, 2]).min(), .89)
                turn = challenges.turn_distance(name, .5)
                if name == "toys":
                    self.assertEqual(len(boxes), challenges.COUNTS[level])
                    pair = np.abs(boxes[:, None, :2] - boxes[None, :, :2])
                    overlap = (pair < (boxes[:, None, 2:4] + boxes[None, :, 2:4])).all(-1)
                    self.assertEqual(overlap.sum(), len(boxes))
                else:
                    left, right = boxes[:, 0]-boxes[:, 2], boxes[:, 0]+boxes[:, 2]
                    np.testing.assert_allclose(left[1:], right[:-1])
                    self.assertAlmostEqual(boxes[3, 4], 4*(.02+.01*level))
                    self.assertGreaterEqual(2 * boxes[0, 2], .27)
                    if level > 10:
                        legacy = challenges.layout(name, np.random.default_rng(7), 1., .5)
                        np.testing.assert_array_equal(boxes[:, :4], legacy[:, :4])
                    self.assertGreater(turn - left[3], .5)
                    if name == "stairs":
                        self.assertGreater(right[3] - turn, .8)
                        continue
                self.assertGreater(turn - (boxes[:, 0] + boxes[:, 2]).max(), .5)

    def test_highest_stairs(self):
        for name in challenges.STAIRS:
            env = T1Env(terrain=name, difficulty=1.8, seed=11)
            env.reset()
            expected = [.2, .4, .6, .8] + ([.6, .4, .2] if name == "bridge" else [])
            np.testing.assert_allclose(env.height_at(env.boxes[:, :2]), expected)
            with self.assertRaises(ValueError):
                T1Env(terrain=name, difficulty=1.81)
        for name in ("toys", "stones"):
            with self.assertRaises(ValueError):
                T1Env(terrain=name, difficulty=1.1)

    def test_contact_debounce_per_toy(self):
        cooldown = np.zeros(2, np.int32)
        def sample(a, b):
            nonlocal cooldown
            cooldown, n = challenges.contact_events(np, cooldown, np.array([a, b]), 10)
            return int(n)
        self.assertEqual(sample(.5, 1), 1)
        self.assertEqual(sample(1, 1), 1)
        for _ in range(9):
            sample(0, 0)
        self.assertEqual(sample(1, 0), 0)
        self.assertEqual(sample(1, 1), 1)

    def test_top_dwell_then_reverse(self):
        env = T1Env(terrain="stairs", difficulty=1, wait_s=.3)
        env.reset()
        env.data.qpos[0] = env.turn + .02
        env.data.qpos[2] += .48
        for _ in range(65):
            obs, reward, done, trunc, info = env.step(np.zeros(12))
            self.assertFalse(done or trunc)
            self.assertGreater(reward, 0.)
            if info["stage"] == "back":
                break
        self.assertLess(obs["command"][0], 0.)
        self.assertGreater(env.data.qpos[2], .8)
        self.assertAlmostEqual(env.height_at(np.array([[env.turn, 0.]]))[0], .48)


@unittest.skipUnless(importlib.util.find_spec("mujoco.mjx") and importlib.util.find_spec("warp"),
                     "Install MJX-Warp for cross-backend checks")
class ChallengeWarp(unittest.TestCase):
    def test_physics_and_depth(self):
        from .mjx_env import WarpEnv
        from .curriculum import EpisodeTracker
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        for name in challenges.TASKS:
            cfg = dict(terrain=name, difficulty=1.8 if name in challenges.STAIRS else 1.,
                       camera="tof_main", approach_m=.5, stable=True)
            tracker = EpisodeTracker(2, cfg)
            env = WarpEnv(2, cfg, 24, device)
            self.addCleanup(env.close)
            obs = env.reset()
            for i in range(2):
                ref = T1Env(seed=24+i, **cfg).reset()
                for k in ("pose", "depth", "height", "command"):
                    np.testing.assert_allclose(obs[k][i].cpu().numpy(), ref[k], atol=.0001, err_msg=name+k)
            old = env.layouts.copy()
            env.reset_done(np.array([True, False]), dict(cfg, difficulty=0.))
            np.testing.assert_array_equal(old[1], env.layouts[1])
            self.assertFalse(np.array_equal(old[0], env.layouts[0]))
            if name == "toys":
                # Place the front sole slightly inside a toy on the return.
                foot = np.asarray(env.data.site_xpos)[0, env.task.sites[0]].copy()
                tile = env.layouts[0, 0]
                offset = tile[:2] - foot[:2]
                q = env.data.qpos.at[0, :2].add(offset).at[0, 2].add(tile[4] + .019 - foot[2])
                env.state["stage"] = env.state["stage"].at[0].set(2)
            else:
                # The true height reference must follow the top surface.
                tile = env.layouts[0, 3]
                q = env.data.qpos.at[0, 0].set(tile[0]).at[0, 2].add(tile[4])
            env.data = env.data.replace(qpos=q)
            rows, m, done, _, _ = env.step_torch(torch.zeros((2, 12), device=device), tracker)
            self.assertFalse(done.any(), name)
            self.assertTrue(torch.isfinite(m["reward"]).all())
            if name == "toys":
                self.assertGreater(m["toy_peak_n"][0].item(), .5)
                self.assertGreater(m["toy_back_events"][0].item(), 0)
                self.assertEqual(m["toy_events"][1].item(), 0)
                # Going home after a hit is an arrival, not a clean success.
                q = env.data.qpos.at[0].set(env.home)
                env.data = env.data.replace(qpos=q, qvel=env.data.qvel.at[0].set(0.))
                _, m, done, _, _ = env.step_torch(torch.zeros((2, 12), device=device), tracker)
                self.assertTrue(done[0] and m["arrived"][0] and not m["success"][0])
                self.assertEqual(tracker.metrics()["arrival_rate"], 1.)
                env.reset_done(done, cfg)
                self.assertEqual(int(env.state["total"][0]), 0)
