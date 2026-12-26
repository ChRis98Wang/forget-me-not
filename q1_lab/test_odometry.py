"""Compare batched sensor odometry with the original isolated FK estimator."""

import os
import unittest

import torch

from q1_core.contract import NOMINAL
from q1_core.prepare import load_model

from .odometry import Odometry


@unittest.skipUnless(os.environ.get("Q1_MODEL"), "requires Q1_MODEL")
class OdometryTests(unittest.TestCase):
    def test_sensor_replay_matches_kinematics_and_selective_reset(self):
        import mujoco

        from q1_core.navigation import Navigator

        model_path = os.environ["Q1_MODEL"]
        model = mujoco.MjModel.from_xml_string(load_model(model_path).decode())
        estimate = Odometry(model_path, num_envs=4, device="cpu")

        def original():
            return Navigator(model, [0.0, 0.0], 0.0, 1.0, 0.0, False)

        calculators = [original() for _ in range(4)]
        random = torch.Generator().manual_seed(459)
        nominal = torch.as_tensor(NOMINAL)
        for tick in range(47):
            ids = torch.tensor([2, 0, 3, 1] if tick % 2 == 0 else [3, 1])
            if tick in (14, 27):
                estimate.reset(torch.tensor([2, 3]))
                calculators[2] = original()
                calculators[3] = original()
            imu = torch.randn((len(ids), 6), generator=random) * 0.3
            imu[:, 5] -= 1.0
            imu[0, 2] += 12.0
            q = nominal + torch.randn((len(ids), 22), generator=random) * 0.3
            xy, yaw = estimate.step(ids, imu, q)
            for row, env in enumerate(ids.tolist()):
                ref = calculators[env]
                ref._track(imu[row].numpy(), q[row].numpy())
                torch.testing.assert_close(estimate.last_feet[env], torch.as_tensor(ref.last_feet).float(),
                                           atol=2e-7, rtol=2e-6)
                torch.testing.assert_close(xy[row], torch.as_tensor(ref.xy).float(), atol=1e-6, rtol=2e-6)
                self.assertAlmostEqual(float(yaw[row]), ref.yaw, places=6)
            for env, ref in enumerate(calculators):
                torch.testing.assert_close(estimate.xy[env], torch.as_tensor(ref.xy).float(), atol=1e-6, rtol=2e-6)
        self.assertGreater(float(estimate.xy.norm()), 0.0)

    def test_empty_batch_does_not_advance(self):
        estimate = Odometry(os.environ["Q1_MODEL"], num_envs=3, device="cpu")
        no_ids = torch.empty(0, dtype=torch.long)
        estimate.reset(no_ids)
        xy, yaw = estimate.step(no_ids, torch.empty(0, 6), torch.empty(0, 22))
        self.assertEqual((0, 2), xy.shape)
        self.assertEqual((0,), yaw.shape)
        self.assertFalse(bool(estimate.started.any()))


if __name__ == "__main__":
    unittest.main()
