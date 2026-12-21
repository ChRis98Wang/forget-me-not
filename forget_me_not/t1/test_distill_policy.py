from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import gait
from .distill_policy import FORMAT, JointController, JointStudent, student_observation
from .inference import T1Controller
from .policy import T1Policy


class DistillPolicyTest(unittest.TestCase):
    def test_observation_and_direct_angles(self):
        model = JointStudent()
        q = model.home.repeat(2, 1)
        qd = torch.arange(24.).reshape(2, 12)
        prev = q + model.joint_scale * .2
        obs = student_observation(torch.zeros(2, 3), torch.tensor([[0., 0., -1.]] * 2),
                                  q, qd, prev, torch.tensor([0., .25]))
        self.assertEqual(obs.shape, (2, 44))
        torch.testing.assert_close(obs[:, 6:18], torch.zeros_like(q))
        torch.testing.assert_close(obs[:, 18:30], qd)
        torch.testing.assert_close(obs[:, 30:42], torch.full_like(q, .2))
        torch.testing.assert_close(obs[:, 42:], torch.tensor([[0., 1.], [1., 0.]]))
        torch.testing.assert_close(model.decode(torch.zeros_like(q)), q)
        raw = torch.tensor([[100.] * 12, [-100.] * 12], requires_grad=True)
        torch.testing.assert_close(model.decode(raw), torch.stack((model.hi, model.lo)))
        model.decode(raw, clamp=False).sum().backward()
        torch.testing.assert_close(raw.grad, model.joint_scale.expand_as(q))

    @torch.inference_mode()
    def test_checkpoint_online_parity_without_ik(self):
        home = torch.tensor(gait.HOME, dtype=torch.float32)
        model = JointStudent(lo=home - .12, hi=home + .24).eval()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "student.pt"
            torch.save(dict(format=FORMAT, student=model.state_dict(), profile="small", frequency=.86), path)
            ctrl = JointController.from_checkpoint(path)
            torch.testing.assert_close(ctrl.policy.hi, model.hi)
            with self.assertRaisesRegex(ValueError, "JointController"):
                T1Controller.from_checkpoint(path)
        inputs = dict(omega=[0., .1, .2], gravity=[0., 0., -1.], q=gait.HOME,
                      qd=np.zeros(12), command=[1., 0., .6, .8, 17.])
        gyro, g, q, qd, cmd = (torch.tensor(v, dtype=torch.float32)[None] for v in inputs.values())
        depth = torch.ones(1, 42, 72)
        with patch.object(gait, "targets", side_effect=AssertionError("IK")), \
                patch.object(gait, "advance", side_effect=AssertionError("legacy gait")):
            for phase0 in (0., .5, 0.):
                ctrl.reset(phase0)
                mem, prev, phase = model.initial(1), home[None], torch.tensor([phase0])
                for tick in range(7):
                    fresh = tick % 5 == 0
                    obs = student_observation(gyro, g, q, qd, prev, phase)
                    mean, mem, _ = model.act(obs, cmd, depth, torch.tensor([fresh]), mem)
                    prev = model.decode(mean)
                    phase = (phase + .86 * .02) % 1.
                    angles = ctrl.step(time_s=tick * .02, **inputs, depth_m=depth[0].numpy(),
                                       depth_time_s=(tick // 5) * .10)
                    np.testing.assert_array_equal(angles, prev[0].numpy())
                    torch.testing.assert_close(ctrl.memory, mem, rtol=0, atol=0)
                    torch.testing.assert_close(ctrl.phase, phase, rtol=0, atol=0)

    def test_contract_guard_and_stale_frame(self):
        model = JointStudent()
        with self.assertRaises(ValueError):
            T1Controller(model)
        with self.assertRaises(ValueError):
            JointController(T1Policy(), frequency=.86)
        ctrl = JointController(model, frequency=.86, max_age_s=.01, timeout_s=.03)
        inputs = dict(omega=[0.] * 3, gravity=[0., 0., -1.], q=gait.HOME,
                      qd=np.zeros(12), command=[1., 0., 0., 1., 17.])
        ctrl.step(time_s=0., **inputs, depth_m=np.ones((190, 288)), depth_time_s=0.)
        ctrl.step(time_s=.02, **inputs)
        with self.assertRaises(TimeoutError):
            ctrl.step(time_s=.04, **inputs)
        self.assertEqual(ctrl.time_s, .02)
        ctrl.reset()
        with self.assertRaises(ValueError):
            ctrl.step(time_s=.06, **inputs)
