"""Waypoint deployment contract and replay against native MuJoCo."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np
import torch

from . import gait, waypoint
from .env import T1Env
from .inference import T1Controller
from .policy import T1Policy
from .test_inference import _tick


class WaypointInferenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @torch.inference_mode()
    def test_checkpoint_matches_native_in_both_directions(self):
        cfg = dict(command_mode="waypoint", speed=.23, frequency=1.75, duty=.61,
                   stable=True, terrain="toys", camera="tof_main", seed=42)
        env = T1Env(**cfg)
        actor = T1Policy(command_mode="waypoint").eval()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.pt"
            torch.save(dict(model=actor.state_dict(), profile="small", env=cfg), path)
            ctrl = T1Controller.from_checkpoint(path)
        self.assertEqual(ctrl.command_mode, "waypoint")
        self.assertEqual(ctrl.speed, env.speed)

        for direction in (1, -1):
            obs = env.reset()
            data = env.data
            if direction < 0:
                # Simulate the start of the reverse leg, still facing +X.
                env.stage, env.wp_index = "back", waypoint.COUNT - 1
                data.qpos[:2] = env.path[-1]
                mujoco.mj_forward(env.model, data)
                obs = env._observe()
            ctrl.reset()
            memory = actor.initial(1)
            for i in range(18):
                args = [torch.as_tensor(obs[key])[None] for key in ("proprio", "command", "depth", "fresh")]
                mean, memory, _ = actor.act(*args, memory)
                angles = ctrl.step(
                    time_s=i * gait.DT, omega=data.qvel[3:6], gravity=-data.xmat[env._base].reshape(3, 3)[2],
                    q=data.qpos[env._q], qd=data.qvel[env._qd], command=obs["command"],
                    depth_m=obs["depth"], depth_time_s=(i - i % 5) * gait.DT,
                )
                obs, *_ = env.step(mean[0].numpy())
                self.assertEqual(ctrl.state, env.state)
                np.testing.assert_array_equal(angles, data.ctrl)
                torch.testing.assert_close(ctrl.memory, memory, atol=0, rtol=0)
            self.assertAlmostEqual(ctrl.state.speed, direction * env.speed)

    def test_validate_before_advancing_controller(self):
        ctrl = T1Controller(T1Policy(command_mode="waypoint"), stable=True)
        valid = [3., 4., 0., 1., 10.]
        for cmd in ([.2, 0., 0.], [3.01, 4., 0., 1., 10.], [np.nan, 0., 0., 1., 10.],
                    [0., 0., 0., 0., 10.], [0., 0., 1., 1., 10.], [0., 0., 0., 1., -1.],
                    [0., 0., 0., 1., 1e40]):
            with self.subTest(cmd=cmd), self.assertRaises(ValueError):
                _tick(ctrl, 0., 0., command=cmd)
        with self.assertRaisesRegex(ValueError, "route_pose"):
            _tick(ctrl, 0., 0., command=valid, route_pose=(0., 0.))
        self.assertIsNone(ctrl.time_s)
        self.assertFalse(ctrl.memory.any())
        _tick(ctrl, 0., 0., command=valid)
        self.assertGreater(ctrl.state.speed, 0.)
        _tick(ctrl, gait.DT, command=[3., 4., 0., 1., 0.])
        self.assertEqual(ctrl.state.speed, 0.)
