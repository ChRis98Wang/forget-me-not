"""The online student and its batched simulator use the same ToF timing contract."""
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import gait
from .distill_policy import FORMAT, JointController, JointStudent, student_observation


class SyncDeploymentTest(unittest.TestCase):
    def test_fresh_frame_age_must_fit_motion_history(self):
        with self.assertRaisesRegex(ValueError, "odometry history"):
            JointController(JointStudent(sync_read=True), frequency=3.2, max_age_s=.18)
        # Legacy deployments never backdate a pose and retain their timing limits.
        JointController(JointStudent(), frequency=3.2, max_age_s=.18)

    @torch.inference_mode()
    def test_exposure_stamp_reuse_timeout_and_reset(self):
        model = JointStudent(sync_read=True).eval()
        with TemporaryDirectory() as root:
            path = Path(root) / "student.pt"
            torch.save(dict(format=FORMAT, student=model.state_dict(), profile="small",
                            frequency=3.2, config=dict(sync_read=True, gait="trot-precision")), path)
            ctrl = JointController.from_checkpoint(path, max_age_s=.12, timeout_s=.18)
        self.assertTrue(ctrl.policy.sync_read)
        inputs = dict(omega=[0., 0., .1], gravity=[0., 0., -1.], q=gait.HOME,
                      qd=np.zeros(12), command=[1., 0., 0., 1., 17.])
        gyro, g, q, qd, cmd = (torch.tensor(v, dtype=torch.float32)[None] for v in inputs.values())
        # At tick 8 the packet has a newer timestamp but was already too old
        # to accept. The previous exposure remains valid through tick 9.
        stamps = [-.04, -.04, None, -.06, None, .01, -.01, None, .02, .01]
        frames = [0, 0, 0, 0, 0, 5, 5, 5, 5, 5]
        with patch.object(gait, "targets", side_effect=AssertionError("IK")):
            state, previous, phase = model.initial(1), model.home[None], torch.zeros(1)
            for i, (stamp, frame) in enumerate(zip(stamps, frames)):
                now = i * gait.DT
                packet = np.full((42, 72), 1. + i / 10, np.float32) if stamp is not None else None
                age = torch.tensor([now - stamps[frame]])
                with patch.object(ctrl.policy, "act", wraps=ctrl.policy.act) as act:
                    actual = ctrl.step(time_s=now, **inputs, depth_m=packet, depth_time_s=stamp)
                    torch.testing.assert_close(act.call_args.kwargs["depth_age_s"], age)
                obs = student_observation(gyro, g, q, qd, previous, phase)
                depth = torch.full((1, 42, 72), 1. + frame / 10)
                mean, state, _ = model.act(obs, cmd, depth, torch.tensor([frame == i]), state, depth_age_s=age)
                previous = model.decode(mean)
                phase = (phase + gait.DT * 3.2) % 1.
                torch.testing.assert_close(ctrl.memory, state)
                np.testing.assert_allclose(actual, previous[0].numpy(), atol=1.e-6)
            with self.assertRaises(TimeoutError):
                ctrl.step(time_s=len(stamps) * gait.DT, **inputs)
        ctrl.reset()
        torch.testing.assert_close(ctrl.memory, model.initial(1))
        with self.assertRaisesRegex(ValueError, "recent depth"):
            ctrl.step(time_s=1., **inputs)

    @unittest.skipUnless(find_spec("warp"), "optional Warp runtime missing")
    @torch.inference_mode()
    def test_stream_forwards_only_sensor_data_and_exposure_age(self):
        from . import distill_rollout

        model = JointStudent(sync_read=True).eval()
        cmd = torch.tensor([[1., 0., 0., 1., 17.]]).repeat(2, 1)
        task = SimpleNamespace(toys=[], waypoint=lambda *args, **kwargs: cmd)
        p, R = torch.zeros(2, 3), torch.eye(3).repeat(2, 1, 1)
        legs = SimpleNamespace(task=task, did_reset=True, phase=torch.zeros(2),
                               dynamics=SimpleNamespace(intensity=torch.tensor([1., .2])),
                               actuated=torch.arange(12), remaining=None, route=None,
                               state=lambda: (p, R, torch.zeros_like(p)))
        env = SimpleNamespace(num_envs=2, device="cpu", legs=legs)
        sensors = (None, R, None, torch.zeros_like(p), model.home.repeat(2, 1), torch.zeros(2, 12))
        depth = torch.ones(2, 42, 72)
        with patch.object(distill_rollout, "ToyCamera") as create:
            camera = create.return_value
            camera.track_exposure = False
            stream = distill_rollout.Stream(env, None, model, 123, "v25")
        self.assertTrue(create.call_args.kwargs["mesh"])
        expected = model.initial(2)
        for tick in range(6):
            # Vary simulator poses independently from measured sensors.
            # The resulting odometry labels must never influence the controller.
            fresh = [tick == 0, tick in (0, 5)]
            p[1, 0] += .2
            camera.fresh_ids = [i for i, flag in enumerate(fresh) if flag]
            camera.capture.return_value = depth, torch.tensor(fresh)
            camera.depth_age_s = torch.tensor([tick * gait.DT, .06 if tick == 5 else tick * gait.DT])
            with patch.object(model, "act", wraps=model.act) as act:
                command, row = stream._student(legs, sensors, tick)
                torch.testing.assert_close(act.call_args.kwargs["depth_age_s"], camera.depth_age_s)
            torch.testing.assert_close(row["depth_age_s"], camera.depth_age_s)
            torch.testing.assert_close(row["proprio"][0], row["proprio"][1])
            if tick == 0:
                perturbed = row["command"].clone()
                self.assertFalse(torch.equal(perturbed, cmd))
            torch.testing.assert_close(row["command"], perturbed)
            mean, expected, _ = model.act(row["proprio"], row["command"], depth, row["fresh"], expected,
                                           depth_age_s=camera.depth_age_s)
            torch.testing.assert_close(command, model.decode(mean))
            torch.testing.assert_close(stream.state, expected)
            stream.reset.zero_()
            legs.did_reset = False
        self.assertGreater(row["motion"][1, 0].item(), .1)
