"""Run the direct stair command scheduler through the real CPU Warp bridge."""
import importlib.util
import unittest

import numpy as np
import torch

from . import gait, stair_speed
from .curriculum import EpisodeTracker
from .env import T1Env


@unittest.skipUnless(importlib.util.find_spec("mujoco.mjx") and importlib.util.find_spec("warp"),
                     "Install the MJX-Warp environment")
class DirectStairWarpTests(unittest.TestCase):
    def test_program_stage_changes_and_masked_reset(self):
        from .mjx_env import WarpEnv

        cfg = dict(terrain="bridge", difficulty=1.8, approach_m=.5, speed=.2, wait_s=gait.DT,
                   camera="tof_v25", stable=True, command_mode="velocity", stair_velocity=True)
        batch = WarpEnv(2, cfg, 40, torch.device("cpu"))
        self.addCleanup(batch.close)
        tracker = EpisodeTracker(2, cfg)
        rows = batch.reset()
        programs = batch.programs.copy()
        refs = [T1Env(**cfg, seed=40+i) for i in range(2)]
        for i, ref in enumerate(refs):
            native = ref.reset()
            np.testing.assert_array_equal(programs[i], ref.program)
            np.testing.assert_array_equal(rows["command"][i], native["command"])
            np.testing.assert_allclose(batch.layouts[i], ref.boxes, atol=1.e-6)
        np.testing.assert_allclose(batch.layouts[:, :4, 4], [[.2, .4, .6, .8]]*2)
        self.assertTrue(np.all(programs[:, 0, 1:] != 0.))

        def advance(previous):
            # The observed command changes at stage and quarter boundaries.
            # Reward errors must still use the command that drove this action.
            cmd = previous["command"].numpy().copy()
            obs, info, done, *_ = batch.step_torch(torch.zeros(2, 12), tracker)
            self.assertFalse(done.any())
            self.assertTrue(torch.isfinite(info["reward"]).all())
            r = np.asarray(batch.data.xmat[:, batch.task.base]).reshape(2, 3, 3)
            v = np.asarray(batch.data.qvel)
            forward = r[:, :2, 0]
            forward = forward / np.linalg.norm(forward, axis=1, keepdims=True)
            left = forward[:, ::-1] * [-1., 1.]
            measured = np.stack(((forward*v[:, :2]).sum(1), (left*v[:, :2]).sum(1), v[:, 5]), axis=-1)
            errors = torch.stack([info[k] for k in stair_speed.KEYS], dim=-1).numpy()
            np.testing.assert_allclose(errors, np.abs(measured-cmd), atol=1.e-6)
            np.testing.assert_array_equal(obs["command"], np.asarray(batch.state["velocity_cmd"]))
            return obs

        # Move only world 0 to the flat far pad. World 1 crosses a pulse boundary.
        batch.data = batch.data.replace(qpos=batch.data.qpos.at[0, 0].set(batch.task.turn+.04))
        batch.state["stage_tick"] = batch.state["stage_tick"].at[1].set(stair_speed.BLOCK//4-1)
        batch.state["speed"] = batch.state["speed"].at[1].set(programs[1, 0, 0])
        rows = advance(rows)
        np.testing.assert_array_equal(batch.state["stage"], [1, 0])
        np.testing.assert_array_equal(batch.state["stage_tick"], [0, stair_speed.BLOCK//4])
        np.testing.assert_array_equal(rows["command"][0], np.zeros(3))
        np.testing.assert_allclose(rows["command"][1], programs[1, 0] * [1., -1., -1.])
        self.assertAlmostEqual(float(batch.state["speed"][1]), programs[1, 0, 0])
        rows = advance(rows)
        np.testing.assert_array_equal(batch.state["stage"], [2, 0])
        self.assertEqual(int(batch.state["stage_tick"][0]), 0)
        np.testing.assert_allclose(rows["command"][0], programs[0, stair_speed.BLOCKS] * [-1., 1., 1.])
        rows = advance(rows)
        self.assertLess(float(batch.state["speed"][0]), 0.)

        # A curriculum change and new command draw affect only the reset robot.
        reset = batch.reset_done(np.array([False, True]), dict(cfg, difficulty=0.))
        refs[1].difficulty = 0.
        ref = refs[1].reset()
        np.testing.assert_array_equal(batch.state["stage"], [2, 0])
        np.testing.assert_array_equal(batch.state["stage_tick"], [1, 0])
        np.testing.assert_array_equal(batch.programs[0], programs[0])
        self.assertFalse(np.array_equal(batch.programs[1], programs[1]))
        np.testing.assert_array_equal(batch.programs[1], refs[1].program)
        np.testing.assert_array_equal(batch.state["program"], batch.programs)
        np.testing.assert_array_equal(reset["command"][0], rows["command"][0])
        np.testing.assert_array_equal(reset["command"][1], ref["command"])
        np.testing.assert_allclose(batch.layouts[:, 3, 4], [.80, .08])
        advance(reset)
