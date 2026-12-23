"""Check the command-space foot loss against MuJoCo and split recurrent replay."""
from importlib.util import find_spec
import unittest

import torch
from torch.nn import functional as F

from .distill_fk import command_feet, foot_loss


@unittest.skipUnless(find_spec("t1") and find_spec("qyro_t1"), "Requires the Toy Lab checkout")
class FootLossTest(unittest.TestCase):
    @unittest.skipUnless(find_spec("mujoco"), "Requires MuJoCo")
    def test_sites_match_mujoco_with_passive_wheels(self):
        import mujoco
        import numpy as np
        from t1 import robot

        model = mujoco.MjModel.from_xml_string(robot.robot_xml())
        data = mujoco.MjData(model)
        rng = np.random.default_rng(52)
        commands, sites = [], []
        for _ in range(6):
            data.qpos[:] = robot.QPOS0
            data.qpos[:7] = [0., 0., 0., 1., 0., 0., 0.]
            data.qpos[7:] += rng.normal(0., .28, 14)
            mujoco.mj_forward(model, data)
            commands.append(data.qpos[model.jnt_qposadr[model.actuator_trnid[:, 0]]])
            points = np.stack([data.site(name).xpos for name in robot.FOOT_SITES])
            points[:, 2] -= robot.RADII
            sites.append(points)
        q = torch.from_numpy(np.stack(commands)).reshape(2, 3, 12)
        np.testing.assert_allclose(command_feet(q), np.stack(sites).reshape(2, 3, 4, 3), atol=1e-8)
        with self.assertRaises(ValueError):
            command_feet(q[..., :10])

    def test_weights_and_gradients(self):
        from t1 import robot

        teacher = torch.tensor(robot.HOME, dtype=torch.float64).reshape(1, 1, 12).requires_grad_()
        pred = (teacher.detach() + .02).requires_grad_()
        focus = torch.tensor([[1.4]], requires_grad=True)
        swing = torch.tensor([[[True, False, False, True]]])
        valid = torch.ones(1, 1, dtype=torch.bool)
        loss, stats = foot_loss(pred, teacher, valid, swing, focus)
        x, y = command_feet(pred), command_feet(teacher)
        expected = F.smooth_l1_loss(x, y, reduction="none", beta=.01).mean(-1)
        torch.testing.assert_close(loss, (expected * torch.tensor([2, 1, 1, 2])).sum() * (focus.item() / 6))
        self.assertEqual(stats["fk_swing_count"], 2)
        self.assertEqual(stats["fk_count"], 4)
        self.assertTrue(all(not value.requires_grad for value in stats.values()))
        loss.backward()
        self.assertIsNone(teacher.grad)
        self.assertIsNone(focus.grad)
        self.assertTrue((pred.grad.reshape(4, 3).norm(dim=-1) > 0).all())
        self.assertTrue(torch.autograd.gradcheck(command_feet, (pred,)))

    def test_precontact_diagnostic_masks_and_no_loss_change(self):
        q = torch.zeros(2, 2, 12, requires_grad=True)
        target = q.detach() + .01
        valid = torch.tensor([[True, False], [True, True]])
        swing = torch.zeros(2, 2, 4, dtype=torch.bool)
        pre = torch.tensor([[True, True], [False, False]])
        args = q, target, valid, swing, valid.float()
        loss, stats = foot_loss(*args, precontact=pre)
        self.assertEqual(stats["fk_pre_count"], 4)
        xy = (command_feet(q[0, 0]) - command_feet(target[0, 0]))[..., :2]
        torch.testing.assert_close(stats["fk_pre_xy_sum_cm"], xy.norm(dim=-1).sum() * 100.)
        self.assertFalse(stats["fk_pre_xy_sum_cm"].requires_grad)
        baseline, base_stats = foot_loss(*args)
        torch.testing.assert_close(loss, baseline)
        self.assertNotIn("fk_pre_count", base_stats)
        with self.assertRaises(ValueError):
            foot_loss(*args, precontact=pre.float())

    def test_invalid_and_split_lanes(self):
        q = torch.arange(72, dtype=torch.float64).reshape(2, 3, 12) / 100.
        valid = torch.tensor([[True, False, True], [False, False, True]])
        focus = torch.tensor([[1., torch.nan, 2.], [torch.nan, torch.nan, 1.]])
        swing = valid.logical_not()[..., None].expand(-1, -1, 4)
        q[~valid] = torch.nan
        q.requires_grad_()
        labels = q.detach() + .01
        loss, stats = foot_loss(q, labels, valid, swing, focus)
        self.assertEqual(stats["fk_swing_count"], 0)
        self.assertEqual(stats["fk_count"], 12)
        self.assertGreater(loss, 0.)
        loss.backward()
        self.assertTrue(torch.isfinite(q.grad).all())
        self.assertFalse(q.grad[~valid].any())
        pieces = [foot_loss(q[:, i], labels[:, i], valid[:, i], swing[:, i], focus[:, i]) for i in range(3)]
        torch.testing.assert_close(loss, sum(part for part, _ in pieces))
        for key, value in stats.items():
            torch.testing.assert_close(value, sum(piece[key] for _, piece in pieces))
        self.assertEqual(foot_loss(q, q, valid, swing, focus)[0], 0.)
