"""The teacher can supervise visual memory but must never supply student inputs."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from . import distill, distill_loss
from .distill_aux import MemoryHeads, foothold_label
from .distill_policy import JointStudent
from .packed import packed_replay


class SupervisionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(613)
        self.model = m = JointStudent()
        self.initial = m.initial(3)
        self.batch = b = dict(
            proprio=torch.randn(8, 3, 44), command=torch.randn(8, 3, 5),
            depth=torch.rand(8, 3, 42, 72), fresh=torch.zeros(8, 3, dtype=torch.bool),
            done=torch.zeros(8, 3, dtype=torch.bool),
            choice=torch.zeros(8, 3, m.actor.long_term_length, dtype=torch.bool),
            teacher=m.home + torch.randn(8, 3, 12) * .08, motion=torch.zeros(8, 3, 3),
            valid=torch.ones(8, 3, dtype=torch.bool),
            terrain_target=torch.rand(8, 3, 324) * .06,
            contact_target=torch.zeros(8, 3), teacher_risk=torch.rand(8, 3))
        b["fresh"][[0, 5]] = True
        b["done"][3, 2] = b["fresh"][4, 2] = True
        b["contact_target"][1, 0] = 1.
        b["valid"][0, 2] = False
        self.args = distill.options(["--toy-root", ".", "--teacher", "frozen.pt", "--device", "cpu"])
        self.args.lr = 0.
        self.teacher = SimpleNamespace(risk_mix=1.)
        self.opt, self.heads = distill._training_modules(m, self.args, self.teacher)

    def update(self, width=3):
        return distill_loss.update_student(self.model, self.opt, self.initial, self.batch,
                                           width, heads=self.heads)

    def test_labels_cannot_change_actions_or_memory_at_fixed_weights(self):
        outputs = []

        def observe(model, initial, inputs, *args, **kwargs):
            self.assertEqual(set(inputs), {"proprio", "command", "depth", "fresh", "done", "choice"})
            out = packed_replay(model, initial, inputs, *args, **kwargs)
            outputs.append((out["mean"].detach().clone(), out["memory"].detach().clone()))
            return out

        keys = ("terrain_target", "contact_target", "teacher_risk")
        with patch.object(distill_loss, "packed_replay", side_effect=observe):
            first = self.update()
            for key in keys:
                self.batch[key] = (1. - self.batch[key]).requires_grad_()
            second = self.update()
        self.assertNotEqual(first["terrain_loss"], second["terrain_loss"])
        self.assertNotEqual(first["risk_bce"], second["risk_bce"])
        for key in keys:
            self.assertIsNone(self.batch[key].grad)
        for before, after in zip(*outputs):
            torch.testing.assert_close(before, after, atol=0., rtol=0.)

    def test_each_loss_backpropagates_through_txl_and_camera_only_on_sensor_side(self):
        m, b = self.model, self.batch
        for height, contact in ((1., 0.), (0., 1.)):
            m.zero_grad(set_to_none=True)
            heads = MemoryHeads(m.actor.memory_dim, height, contact, .25)
            out = packed_replay(m, self.initial, b, return_memory=True)
            predictions = heads(out["memory"], b["proprio"] * m.scale)
            loss, _ = heads.loss_sums(predictions, b, frame_scale=1.)
            loss.backward()
            for module in (m.actor.observation_encoders, m.actor.memory_encoder, m.actor.layers):
                self.assertTrue(any(p.grad is not None and p.grad.abs().max() > 0
                                    for p in module.parameters()))
            for module in (m.actor.module, m.actor.odo_head, m.critic):
                self.assertTrue(all(p.grad is None for p in module.parameters()))

    def test_risk_blends_only_present_soft_labels_and_scores_real_outcomes(self):
        real = torch.tensor([[0., 1., torch.nan]])
        soft = torch.tensor([[.4, .2, torch.nan]])
        valid = torch.tensor([[True, True, False]])
        logits = torch.tensor([[-2., .5, .75]])
        for mix in (0., .25):
            labels = dict(valid=valid, contact_target=real)
            if mix:
                labels["teacher_risk"] = soft
            loss, stats = self.heads.loss_sums((None, logits), labels, 1.)
            target = torch.lerp(real[valid], soft[valid], mix)
            expected = F.binary_cross_entropy_with_logits(logits[valid], target, reduction="sum")
            torch.testing.assert_close(stats["risk_bce"], expected)
            torch.testing.assert_close(loss, self.args.risk_weight * expected)
            torch.testing.assert_close(stats["risk_brier"], (logits[valid].sigmoid()-real[valid]).square().sum())

    def test_masked_frames_and_microbatches(self):
        b = self.batch
        b["terrain_target"][~(b["fresh"] & b["valid"])] = torch.nan
        b["teacher_risk"][~b["valid"]] = torch.nan
        first = self.update()
        self.assertEqual(first["terrain_frames"], 6)
        self.assertEqual(first["risk_teacher_fraction"], .25)
        self.assertAlmostEqual(first["loss"], first["joint_loss"] + first["odometer_loss"] +
                               .02 * first["terrain_loss"] + .05 * first["risk_bce"], delta=1e-5)
        grad = {p: p.grad.clone() for group in self.opt.param_groups for p in group["params"] if p.grad is not None}
        split = self.update(2)
        for key in first:
            self.assertAlmostEqual(first[key], split[key], delta=1e-5, msg=key)
        for p, expected in grad.items():
            torch.testing.assert_close(p.grad, expected, atol=2e-5, rtol=2e-4)
        b["fresh"].zero_()
        self.assertEqual(self.update()["terrain_frames"], 0)

    def test_training_state_is_separate_and_legacy_resume_keeps_baseline(self):
        self.update()
        ck = dict(auxiliary=self.heads.state_dict(), optimizer=self.opt.state_dict())
        opt, heads = distill._training_modules(self.model, self.args, self.teacher, ck)
        self.assertEqual(len(opt.state), len(self.opt.state))
        for p, expected in zip(heads.parameters(), self.heads.parameters()):
            torch.testing.assert_close(p, expected)
        self.assertFalse(set(self.model.parameters()) & set(self.heads.parameters()))
        JointStudent().load_state_dict(self.model.state_dict(), strict=True)
        saved = distill._aux_config(self.args, {})
        self.args.terrain_weight = self.args.risk_weight = None
        self.assertEqual(distill._aux_config(self.args, saved), saved)
        self.args.terrain_weight = self.args.risk_weight = None
        self.assertEqual(distill._aux_config(self.args, {}), {})
        opt, heads = distill._training_modules(self.model, self.args, self.teacher)
        self.assertIsNone(heads)
        self.assertEqual(len(opt.param_groups), 3)

    def test_plan_in_heading_frame_rejects_unselected_or_unsupported_targets(self):
        plan = torch.tensor([[[1., 2.5, 1., 1., 2., 0., 0.],
                              [1., 2.5, 0., 1., 2., 0., 0.],
                              [1., 2.5, 1., 1., 2., 0., -1.],
                              [1., torch.nan, 1., 1., 2., 0., 0.]]], requires_grad=True)
        R = torch.tensor([[[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]]])
        delta, valid = foothold_label(plan, R)
        self.assertFalse(delta.requires_grad)
        self.assertEqual(valid.tolist(), [[True, False, False, False]])
        torch.testing.assert_close(delta[0, 0], torch.tensor([.5, 0.]))
        self.assertFalse(delta[~valid].any())

    def test_precision_plan_head_is_training_only_masked_and_chunk_invariant(self):
        args = distill.options(["--toy-root", ".", "--teacher", "frozen.pt",
                                "--preset", "trot-precision", "--device", "cpu"])
        args.lr = 0.
        self.assertEqual(args.foothold_weight, .01)
        self.opt, self.heads = distill._training_modules(self.model, args, self.teacher)
        b = self.batch
        b["foothold_delta"] = torch.rand(8, 3, 4, 2, requires_grad=True)
        b["swing"] = torch.ones(8, 3, 4, dtype=torch.bool)
        b["swing"][:, :, 2:] = False
        b["foothold_valid"] = torch.ones_like(b["swing"])
        b["foothold_valid"][3, 0, 0] = False
        first = self.update()
        self.assertEqual(first["foothold_labels"], 45)
        self.assertGreater(first["foothold_plan_error_cm"], 0.)
        self.assertIsNone(b["foothold_delta"].grad)
        self.assertTrue(self.heads.foothold[-1].weight.grad.abs().max() > 0)
        self.assertFalse(any("foothold" in k for k in self.model.state_dict()))
        b["foothold_delta"].detach()[~(b["swing"] & b["foothold_valid"])] = torch.nan
        other = self.update(1)
        for key in ("loss", "foothold_loss", "foothold_plan_error_cm"):
            self.assertAlmostEqual(first[key], other[key], delta=1.e-4)
        b["swing"].zero_()
        empty = self.update()
        self.assertEqual(empty["foothold_loss"], 0)
        self.assertNotIn("foothold_plan_error_cm", empty)
        saved = distill._aux_config(args, {})
        args.foothold_weight = None
        self.assertEqual(distill._aux_config(args, saved), saved)
