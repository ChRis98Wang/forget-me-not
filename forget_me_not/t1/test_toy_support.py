"""A toy can register an impact without providing gait support credit."""
import importlib.util
import unittest

import numpy as np

from . import challenges
from .env import T1Env


CONFIG = dict(terrain="toys", difficulty=0., stable=True, approach_m=.5)


def on_toy(foot, toy):
    # Sink the 22 mm front sphere 3 mm into a toy. All feet clear the floor.
    return np.array([toy[0], toy[1], toy[4] + .019]) - foot


class ToySupport(unittest.TestCase):
    def test_native(self):
        for seed, impact in ((25, True), (26, False)):
            env = T1Env(seed=seed, **CONFIG)
            env.reset()
            if impact:
                env.data.qpos[:3] += on_toy(env.data.site_xpos[env._sites[0]], env.boxes[0])
            _, _, _, _, info = env.step(np.zeros(12))
            self.assertTrue(info["stance"].all())
            np.testing.assert_array_equal(info["contacts"], np.full(4, not impact))
            self.assertEqual(info["toy_events"], int(impact))
            self.assertEqual(info["toy_peak_n"] > challenges.TOY_THRESHOLD, impact)

    @unittest.skipUnless(importlib.util.find_spec("mujoco.mjx") and importlib.util.find_spec("warp"),
                         "Optional MJX-Warp environment")
    def test_warp_mixed_batch(self):
        import torch
        from .curriculum import EpisodeTracker
        from .mjx_env import WarpEnv

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        env = WarpEnv(2, CONFIG, 25, device)
        self.addCleanup(env.close)
        env.reset()
        foot = np.asarray(env.data.site_xpos[0, env.task.sites[0]])
        delta = on_toy(foot, env.layouts[0, 0]).astype(np.float32)
        env.data = env.data.replace(qpos=env.data.qpos.at[0, :3].add(delta))
        _, info, done, _, _ = env.step_torch(torch.zeros((2, 12), device=device), EpisodeTracker(2, CONFIG))
        self.assertFalse(done.any())
        # All four legs request stance on the first tick. Only world 1 has floor support.
        self.assertEqual(info["gait_match"].tolist(), [0., 1.])
        self.assertEqual(info["toy_events"].tolist(), [1, 0])
        self.assertGreater(info["toy_peak_n"][0].item(), challenges.TOY_THRESHOLD)
        self.assertEqual(info["toy_peak_n"][1].item(), 0.)
