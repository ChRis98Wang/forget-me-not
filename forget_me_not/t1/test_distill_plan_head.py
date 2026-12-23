"""Plan-action units, phase alignment and gradient boundaries."""
from importlib.util import find_spec
import math
import unittest

import torch

from .distill_aux import MemoryHeads
from .distill_plan_head import PlanAction


def _proprio(phase):
    angle = math.tau * phase
    return torch.cat((phase.new_zeros(*phase.shape, 42), angle.sin()[..., None],
                      angle.cos()[..., None]), -1)


class PlanActionTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(811)
        self.head = PlanAction(16, 3.2)
        self.memory = torch.randn(6, 3, 16)
        self.command = torch.randn(6, 3, 5)
        self.proprio = _proprio(torch.rand(6, 3))

    def test_checkpoint_compatibility_zero_start_and_split_replay(self):
        head = self.head
        aux = MemoryHeads(16, 0., 0., 0., foothold_weight=.01)
        head.predictor.load_state_dict(aux.foothold.state_dict(), strict=True)
        self.assertEqual({k.split(".")[0] for k in head.state_dict()}, {"predictor", "mapper"})
        x = torch.cat((self.memory, self.proprio), -1)
        torch.testing.assert_close(head.predictor(x), aux(self.memory, self.proprio)[2].flatten(-2))
        initial = head(self.memory, self.proprio, self.command)
        self.assertEqual(initial.shape, (6, 3, 12))
        self.assertFalse(initial.any())
        with torch.no_grad():
            head.mapper[-1].weight.normal_(std=.1)
        replay = head(self.memory, self.proprio, self.command)
        self.assertGreater(replay.abs().max(), 0.)
        self.assertLessEqual(replay.abs().max(), .08)
        step = torch.stack([head(*tick) for tick in zip(self.memory, self.proprio, self.command)])
        torch.testing.assert_close(step, replay)
        with self.assertRaises(ValueError):
            head(self.memory, self.proprio, self.command[..., :4])
        with self.assertRaises(ValueError):
            head(self.memory, self.proprio[:, :1], self.command)
        with self.assertRaises(ValueError):
            PlanAction(16, math.nan)

    @torch.no_grad()
    def test_no_bypass_isolated_legs_and_bounded_outliers(self):
        head = self.head
        head.predictor[-1].weight.zero_()
        head.predictor[-1].bias.zero_()
        head.mapper[-1].bias.unflatten(0, (4, 3, 2)).copy_(
            torch.tensor([[1., 0.], [0., 1.], [1., -1.]]))
        # Next ticks are FL/RR swing, FR/RL swing, then full support.
        p = _proprio(torch.tensor([.25, .75, .50]) - .02 * 3.2)
        inputs = self.memory[0], p, self.command[0]
        self.assertFalse(head(*inputs).any())
        head.predictor[-1].bias.copy_(torch.tensor([1., -.5, 1.e20, -1.e20, 0., 0., 0., 0.]))
        correction = head(*inputs).view(3, 4, 3)
        expected = torch.zeros_like(correction)
        expected[0, 0] = .08 * torch.tensor([1., -.5, 1.5]).tanh()
        expected[1, 1] = .08 * torch.tensor([5., -5., 10.]).tanh()
        torch.testing.assert_close(correction, expected)
        self.assertFalse(head(self.memory[0], torch.zeros_like(p), self.command[0]).any())

    @unittest.skipUnless(find_spec("t1"), "Requires the Toy Lab checkout")
    def test_precise_teacher_swing_is_for_next_command(self):
        from t1.gait import PrecisionTrot, TROT_CLOCKS

        phase = torch.arange(1000) / 1000.
        for speed, (hz, duty) in TROT_CLOCKS.items():
            gait = PrecisionTrot("cpu", frequency=hz, duty=duty, speed=speed)
            _, wave, _ = gait.clock((phase + .02 * hz) % 1.)
            gate = PlanAction(16, hz)._swing_gate(_proprio(phase))
            torch.testing.assert_close(gate, wave, atol=3.e-6, rtol=1.e-6)

    def test_mapper_learns_but_predictor_needs_its_own_supervision(self):
        head = self.head
        memory = self.memory.requires_grad_()
        correction = head(memory, self.proprio, self.command)
        (correction - .01).square().sum().backward()
        self.assertIsNone(memory.grad)
        self.assertTrue(all(p.grad is None for p in head.predictor.parameters()))
        self.assertGreater(head.mapper[-1].weight.grad.abs().sum(), 0.)
        aux = MemoryHeads(16, 0., 0., 0., foothold_weight=.01)
        aux.foothold = head.predictor
        pred = aux(memory, self.proprio)
        swing = head._swing_gate(self.proprio) > 0.
        labels = dict(valid=swing.any(-1), swing=swing, foothold_valid=swing,
                      foothold_delta=pred[2].detach() * .10)
        loss, _ = aux.loss_sums(pred, labels, 1.)
        self.assertLess(loss.item(), 1.e-12)
        labels["foothold_delta"] = torch.zeros_like(pred[2], requires_grad=True)
        loss, _ = aux.loss_sums(pred, labels, 1.)
        loss.backward()
        self.assertGreater(memory.grad.abs().sum(), 0.)
        self.assertIsNone(labels["foothold_delta"].grad)
        for param in head.predictor.parameters():
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum(), 0.)
