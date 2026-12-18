"""Direct stair setpoints must agree in the simulator and in inference."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import gait, stair_speed as speed
from .env import T1Env
from .inference import T1Controller
from .policy import T1Policy
from .test_inference import _tick


class StairSpeedTest(unittest.TestCase):
    def test_block_limits_and_signs(self):
        program = speed.sample(speed.generator(2027), .2)
        self.assertTrue(((program[:, 0] >= .14) & (program[:, 0] <= .26)).all())
        self.assertTrue(np.all(np.abs(program[:, 1:]) <= [speed.MAX_VY, speed.MAX_WZ]))
        program[0, 1:] = [.04, -.1]
        block = np.stack([speed.command(np, program, 0, i) for i in range(speed.BLOCK)])
        np.testing.assert_allclose(block[:, 1:].sum(0), 0, atol=1.e-6)
        np.testing.assert_array_equal(block[0], program[0])
        self.assertGreater(block[0, 0], 0.)
        np.testing.assert_array_equal(speed.command(np, program, 1, 35), np.zeros(3))
        back = speed.command(np, program, 2, 0)
        np.testing.assert_allclose(back, program[speed.BLOCKS]*[-1, 1, 1])
        np.testing.assert_allclose(speed.command(np, speed.sample(None, .2, True), 2, 237), [-.2, 0., 0.])

    def test_heading_frame_and_body_gyro(self):
        rotation = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        cmd = np.array([.2, .05, -.17])
        qvel = np.array([-.05, .2, .3, .03, -.04, -.17])
        motion, _, errors = speed.tracking(np, cmd, rotation, qvel)
        self.assertAlmostEqual(motion, 1.)
        np.testing.assert_allclose(list(errors.values()), 0., atol=1.e-7)

    @torch.inference_mode()
    def test_direct_checkpoint_matches_native_without_route_feedback(self):
        cfg = dict(terrain="bridge", difficulty=1.8, stable=True, stair_velocity=True,
                   command_mode="velocity", frequency=1.65, duty=.60, camera="tof_v25")
        env = T1Env(**cfg)
        obs = env.reset()
        env.program[0] = [.2, .04, -.15]
        obs = env._observe()
        env.data.qpos[1] += .1
        np.testing.assert_array_equal(env._observe()["command"], env.program[0])
        env.data.qpos[1] -= .1
        original = T1Policy(camera="tof_v25").eval()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "policy.pt"
            torch.save(dict(profile="small", env=cfg, model=original.state_dict()), path)
            controller = T1Controller.from_checkpoint(path)
        for overrides in (dict(route_pose=[0., 0.]), dict(command=[0., .01, 0.]),
                          dict(command=[.2, 0., .21]), dict(command=[.2, -.07, 0.])):
            with self.assertRaises(ValueError):
                _tick(controller, 0., 0., **overrides)
        memory = original.initial(1)
        for i in range(7):
            args = [torch.as_tensor(obs[k])[None] for k in ("proprio", "command", "depth", "fresh")]
            mean, memory, _ = original.act(*args, memory)
            d = env.data
            targets = controller.step(time_s=i*gait.DT, omega=d.qvel[3:6],
                                      gravity=-d.xmat[env._base].reshape(3, 3)[2],
                                      q=d.qpos[env._q], qd=d.qvel[env._qd], command=obs["command"],
                                      depth_m=obs["depth"], depth_time_s=(i-i%5)*gait.DT)
            obs, _, _, _, info = env.step(mean[0].numpy())
            self.assertEqual(env.state, controller.state)
            np.testing.assert_allclose(targets, d.ctrl, atol=1.e-6)
            self.assertTrue(all(np.isfinite(info[k]) for k in speed.KEYS))
