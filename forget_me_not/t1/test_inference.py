from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from forget_me_not.t1 import gait
from forget_me_not.t1.env import T1Env
from forget_me_not.t1.inference import T1Controller
from forget_me_not.t1.policy import T1Policy


def _tick(controller, t, stamp=None, **overrides):
    fields = dict(time_s=t, omega=[0] * 3, gravity=[0, 0, -1], q=gait.HOME,
                  qd=np.zeros(12), command=[0.2, 0, 0])
    if stamp is not None:
        fields.update(depth_m=np.ones((42, 72)), depth_time_s=stamp)
    return controller.step(**(fields | overrides))


class ControllerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @torch.inference_mode()
    def test_checkpoint_and_mujoco_parity(self):
        cfg = dict(frequency=1.87, duty=0.62, speed=0.2, terrain="flat", wait_s=1)
        env = T1Env(**cfg)
        original = T1Policy().eval()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.pt"
            torch.save(dict(model=original.state_dict(), profile="small", env=cfg), path)
            controller = T1Controller.from_checkpoint(path)
        obs = env.reset()
        memory = original.initial(1)
        for i in range(35):
            now = i * gait.DT
            args = [torch.as_tensor(obs[key])[None] for key in ("proprio", "command", "depth", "fresh")]
            mean, memory, _ = original.act(*args, memory)
            data = env.data
            angles = controller.step(
                time_s=now, omega=data.qvel[3:6], gravity=-data.xmat[env._base].reshape(3, 3)[2],
                q=data.qpos[env._q], qd=data.qvel[env._qd], command=obs["command"],
                depth_m=obs["depth"], depth_time_s=(i - i % 5) * gait.DT,
            )
            obs, *_ = env.step(mean[0].numpy())
            self.assertEqual(controller.state, env.state)
            np.testing.assert_array_equal(angles, data.ctrl)
            torch.testing.assert_close(controller.memory, memory, atol=0, rtol=0)

    def test_duplicate_missed_and_delayed_frames(self):
        ctrl = T1Controller(T1Policy())
        calls = []
        cnn = ctrl.policy.actor.observation_encoders["actor_obs_camera_depth"]
        hook = cnn.register_forward_hook(lambda *args: calls.append(True))
        self.addCleanup(hook.remove)
        first = _tick(ctrl, 0, 0)
        for i in range(1, 17):
            # Repeated stamp, missing frame, old frame, late frame, then current.
            stamp = {1: 0, 2: -0.1, 12: 0.05, 16: 0.30}.get(i)
            _tick(ctrl, i * gait.DT, stamp)
        self.assertEqual(len(calls), 2)
        self.assertEqual(ctrl.depth_time_s, 0.30)
        self.assertNotEqual(ctrl.state.phase, 0)
        ctrl.reset()
        self.assertEqual(ctrl.state, gait.GaitState())
        self.assertIsNone(ctrl.depth_time_s)
        self.assertFalse(ctrl.memory.any())
        np.testing.assert_array_equal(_tick(ctrl, 0, 0), first)

    def test_invalid_inputs_and_timeout(self):
        ctrl = T1Controller(T1Policy(), max_age_s=0.04, timeout_s=0.12)
        for overrides in (dict(omega=[np.nan, 0, 0]), dict(gravity=[0, 0, -9.81]),
                          dict(q=np.zeros(14)), dict(command=[0, 1, 0]),
                          dict(depth_m=np.zeros((42, 72))), dict(depth_time_s=1)):
            with self.assertRaises(ValueError):
                _tick(ctrl, 0, 0, **overrides)
        self.assertIsNone(ctrl.time_s)
        with self.assertRaises(ValueError):
            _tick(ctrl, 0)
        _tick(ctrl, 0, 0)
        with self.assertRaises(ValueError):
            _tick(ctrl, 0)
        for i in range(1, 7):
            _tick(ctrl, i * gait.DT)
        with self.assertRaises(TimeoutError):
            _tick(ctrl, 0.14)
