"""CPU checks for supervision of the FMN visual policy and its side odometer."""
import unittest

import torch

from . import train
from .distill_loss import update_student
from .distill_policy import JointStudent


class DistillLossTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(1729)
        self.model = m = JointStudent()
        self.initial = m.initial(3)
        self.optimizer = train.make_optimizer(m, 1e-3)
        self.batch = b = dict(
            proprio=torch.randn(8, 3, 44), command=torch.randn(8, 3, 5),
            depth=torch.rand(8, 3, 42, 72), fresh=torch.zeros(8, 3, dtype=torch.bool),
            done=torch.zeros(8, 3, dtype=torch.bool),
            choice=torch.zeros(8, 3, m.actor.long_term_length, dtype=torch.bool),
            teacher=m.home + torch.randn(8, 3, 12) * .08, motion=torch.randn(8, 3, 3) * .005,
            valid=torch.ones(8, 3, dtype=torch.bool))
        b["fresh"][[0, 5]] = True
        b["done"][2, 1] = b["fresh"][3, 1] = True
        b["motion"][0] = 0.
        b["motion"][3, 1] = 0.

    def update(self, width=2):
        return update_student(self.model, self.optimizer, self.initial, self.batch, width)

    def test_online_parity_and_supervision(self):
        m, b = self.model, self.batch
        b["teacher"].requires_grad_()
        with torch.no_grad():
            ref = train.replay(m, self.initial, b)
            errors = m.decode(ref["mean"]) - b["teacher"]
            odo = train.odometer_loss(ref["step"], b["motion"], b["done"])
        stats = self.update()
        self.assertAlmostEqual(stats["joint_mae_rad"], errors.abs().mean().item(), places=6)
        self.assertAlmostEqual(stats["joint_rmse_rad"], errors.square().mean().sqrt().item(), places=6)
        self.assertAlmostEqual(stats["odometer_loss"], odo.item(), places=5)
        self.assertEqual(stats["valid_samples"], 24)
        self.assertIsNone(b["teacher"].grad)
        self.assertIsNone(m.log_std.grad)
        self.assertTrue(all(p.grad is None for p in m.critic.parameters()))
        for component in (m.actor.odo_head, m.actor.observation_encoders, m.actor.layers, m.actor.module):
            self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0 for p in component.parameters()))

    def test_invalid_ticks_and_unequal_microbatches(self):
        b = self.batch
        b["valid"][:4, 0] = b["valid"][:, 1] = False
        for key in ("teacher", "motion"):
            b[key][~b["valid"]] = float("nan")
        self.optimizer = train.make_optimizer(self.model, 0.)
        stats = self.update(3)
        grads = {n: p.grad for n, p in self.model.named_parameters() if p.grad is not None}
        split = self.update(1)
        self.assertEqual(split["valid_samples"], 12)
        for name, value in stats.items():
            self.assertAlmostEqual(split[name], value, delta=1e-5)
        for name, expected in grads.items():
            torch.testing.assert_close(self.model.get_parameter(name).grad, expected, atol=2e-5, rtol=2e-4)

    def test_no_step_if_no_labels_or_nonfinite_gradient(self):
        self.batch["valid"].fill_(False)
        self.assertEqual(self.update()["student_updates"], 0)
        self.batch["valid"].fill_(True)
        self.model.actor.module[-1].weight.register_hook(lambda g: g * float("nan"))
        with self.assertRaises(FloatingPointError):
            self.update()
        self.assertFalse(self.optimizer.state)

    def test_over_limit_predictions_receive_corrective_gradient(self):
        bias = self.model.actor.module[-1].bias
        with torch.no_grad():
            bias.fill_(40.)
        self.batch["teacher"][:] = self.model.home
        stats = self.update()
        self.assertAlmostEqual(stats["joint_mae_rad"], (self.model.hi - self.model.home).mean().item(), places=5)
        self.assertTrue((bias < 40.).all())


if __name__ == "__main__":
    unittest.main()
