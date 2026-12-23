"""Control-rate memory query must agree with causal packed distillation replay."""
import math
import unittest

import torch

from . import train
from .distill_aux import MemoryHeads
from .distill_loss import update_student
from .distill_policy import JointStudent
from .packed import packed_replay
from .sync_read import exposure_offset


class SyncReadTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(129)

    def test_optical_pose_uses_previous_heading_and_fractional_interval(self):
        steps = torch.tensor([[[.02, 0., 0.], [.02, 0., math.pi/2]]]).repeat(4, 1, 1)
        target = torch.tensor([[0., 0., 0.], [0., .01, -math.pi/4],
                               [0., .02, -math.pi/2], [0., .04, -math.pi/2]])
        torch.testing.assert_close(exposure_offset(steps, torch.tensor([0., .01, .02, .04])), target)

    @staticmethod
    def batch(m, t=17):
        b = dict(proprio=torch.randn(t, 3, 44), command=torch.randn(t, 3, 5),
                 depth=.3 + torch.rand(t, 3, 42, 72), fresh=torch.zeros(t, 3, dtype=torch.bool),
                 done=torch.zeros(t, 3, dtype=torch.bool), depth_age_s=torch.rand(t, 3) * .12,
                 choice=torch.zeros(t, 3, m.actor.long_term_length, dtype=torch.bool))
        b["fresh"][::5, 0] = True
        b["fresh"][[1, 4, 5, 10, 15], 1] = True
        b["done"][[3, 4], 1] = True
        return b

    def test_readout_gradient_matches_explicit_unroll_and_full_cache(self):
        for profile in ("small", "paper"):
            with self.subTest(profile=profile):
                m = JointStudent(profile, sync_read=True)
                a = m.actor
                state = m.initial(3)
                with torch.no_grad():
                    for param in (a.age_rel_map, a.pose_proj, a.pose_read, a.pose_bias):
                        param.normal_(0, .025)
                    a.odo_head.weight.mul_(10)
                    cache, flags, readout, _ = a._unpack(state[None])
                    cache.normal_(0, .15)
                    flags.fill_(1.)
                    readout.normal_()
                    _, n, tau, _ = a._split_selection(state)
                    n.fill_(210)
                    tau.copy_(torch.arange(11, 211))
                    a._split_pose(state).normal_(0, .25)
                    state[:, a.state_dim - 1] = 1.
                    state[:, -21:].normal_(0, .01)
                b = self.batch(m)
                b["choice"][[0, 5], 0, 12] = True
                b["depth"].requires_grad_()
                params = [b["depth"], m.sync_reader.position.weight, m.sync_reader.query.weight,
                          m.actor.module[-1].weight, a.layers[0].q_proj.weight]
                def evaluate(fn):
                    out = fn(m, state, b)
                    grad = torch.autograd.grad(out["mean"].sum(), params)
                    return out, grad
                actual, gradients = evaluate(packed_replay)
                expected, reference = evaluate(train.replay)
                for name in ("mean", "height", "step"):
                    torch.testing.assert_close(actual[name], expected[name], atol=5.e-6, rtol=1.e-4)
                for left, right in zip(gradients, reference):
                    torch.testing.assert_close(left, right, atol=2.e-5, rtol=2.e-4)
                    self.assertGreater(left.abs().max().item(), 0)
                self.assertFalse(gradients[0][~b["fresh"]].any())

    def test_held_frames_read_without_write_and_no_label_gradients(self):
        m = JointStudent(sync_read=True)
        state = m.initial(3)
        b = self.batch(m, 128)
        inputs = {k: v[0] for k, v in b.items()}
        with torch.no_grad():
            _, primed, _ = train._sample_action(m, inputs, state, [0])
            inputs["fresh"] = torch.zeros(3, dtype=torch.bool)
            a, held, _ = train._sample_action(m, inputs, primed, [])
            split, _, _ = train._sample_action(m, inputs, primed, [], width=1)
            torch.testing.assert_close(a, split, atol=1.e-6, rtol=1.e-4)
            inputs["depth_age_s"] = inputs["depth_age_s"] + .05
            other, _, _ = train._sample_action(m, inputs, primed, [])
            self.assertFalse(torch.equal(a[0], other[0]))
            self.assertTrue(torch.equal(a[1:], other[1:]))
            self.assertTrue(torch.equal(held[:, :m.actor.cache_state_dim], primed[:, :m.actor.cache_state_dim]))
        labels = torch.rand(128, 3, 324, requires_grad=True)
        b.update(terrain_target=labels, teacher=m.home + .1 * torch.randn(128, 3, 12),
                 motion=torch.zeros(128, 3, 3), valid=torch.ones_like(b["done"]),
                 contact_target=torch.zeros(128, 3), swing=torch.ones(128, 3, 4, dtype=torch.bool),
                 foothold_delta=torch.rand(128, 3, 4, 2), foothold_valid=torch.ones(128, 3, 4, dtype=torch.bool))
        heads = MemoryHeads(m.actor.memory_dim, .02, .05, .5, foothold_weight=.01)
        opt = train.make_optimizer(m, 1.e-4)
        opt.add_param_group(dict(params=heads.parameters()))
        stats = update_student(m, opt, state, b, 2, heads=heads, delta_weight=.3)
        self.assertTrue(math.isfinite(stats["loss"]))
        self.assertIsNone(labels.grad)
        self.assertGreater(m.sync_reader.out.weight.grad.abs().max().item(), 0)

    @torch.no_grad()
    def test_no_future_or_previous_episode_keys(self):
        m = JointStudent(sync_read=True)
        b = self.batch(m)
        state = m.initial(3)
        out = packed_replay(m, state, b)
        b["depth"][10:, 0] = .9
        b["depth"][:5, 1] = .6
        b["proprio"][:5, 1] = .3
        other = packed_replay(m, state, b)
        torch.testing.assert_close(other["mean"][:10, 0], out["mean"][:10, 0])
        torch.testing.assert_close(other["mean"][5:, 1], out["mean"][5:, 1])
        with self.assertRaisesRegex(ValueError, "age"):
            m.act(b["proprio"][0], b["command"][0], b["depth"][0], b["fresh"][0], state)
