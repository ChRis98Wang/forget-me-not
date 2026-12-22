"""The shared replay schedule must agree with independent causal unrolls."""
import unittest

import torch

from . import train
from .fmn_value import features
from .packed import _frame_schedule, integrated_steps, packed_replay, packed_value
from .policy import T1Policy


def serial_value(model, batch):
    """Reference with gradients through every camera tick of the critic."""
    c = model.critic
    x = features(c, batch["proprio"] * model.scale, model.encode_command(batch["command"]),
                 batch["height"], batch["velocity"])
    state = batch["critic_initial"]
    values = []
    for t, inputs in enumerate(x):
        state = state.clone()
        state[0, :, c.cache_state_dim + c.memory_dim] = batch["fresh"][t].float() * c.frame_stride
        c._pose_step = batch["target_step"][t]
        readout, state = c._backbone_step(c.memory_encoder(inputs), state, sequence_grad=True,
                                          replay_choice=batch["critic_choice"][t])
        values.append(c.module(c._head_input(readout, c.residual_encoder(inputs))).squeeze(-1))
        state = state.masked_fill(batch["done"][t, :, None], 0.)
    return torch.stack(values)


class FastPackedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_shared_schedule_values_and_gradients(self):
        torch.manual_seed(264)
        m = T1Policy("small", "waypoint", "tof_v25")
        m.enable_fmn_toys()
        n, t = 3, 9
        initial = m.initial(n)
        critic = m.critic.initial_state(n)
        # Include warm start readouts, nontrivial motion and distinct slot choices.
        for a, state in ((m.actor, initial), (m.critic, critic[0])):
            with torch.no_grad():
                a.pose_proj.normal_(0., .02)
                a.pose_read.normal_(0., .02)
                cache, flags, held, _ = a._unpack(state[None])
                cache.normal_(0., .05)
                held.normal_()
                flags.fill_(1.)
                _, number, ticks, _ = a._split_selection(state)
                number.fill_(a.memory_length)
                ticks.copy_(torch.arange(1, 1 + a.memory_length))
        b = dict(proprio=torch.randn(t, n, 44, requires_grad=True), command=torch.randn(t, n, 5),
                 depth=torch.rand(t, n, 42, 72, requires_grad=True), height=torch.randn(t, n, 81, requires_grad=True),
                 velocity=torch.randn(t, n, 3), target_step=torch.randn(t, n, 3) * .01,
                 fresh=torch.zeros(t, n, dtype=torch.bool), done=torch.zeros(t, n, dtype=torch.bool),
                 critic_initial=critic, choice=torch.zeros(t, n, m.actor.long_term_length, dtype=torch.bool))
        b["critic_choice"] = torch.zeros_like(b["choice"])
        b["choice"][0, 0, 3] = b["critic_choice"][0, 0, 6] = True
        b["fresh"][[0, 2, 7], 0] = True
        b["fresh"][[1, 5], 1] = True
        b["done"][-1, 1] = True  # No in-rollout reset.
        b["target_step"].requires_grad_()
        params = dict(m.named_parameters(), **{k: b[k] for k in ("proprio", "depth", "height", "target_step")})

        def evaluate(shared):
            if shared:
                cuts = (b["done"][:-1].any(1).nonzero().flatten() + 1).tolist()
                frames = max(1, int(b["fresh"].sum(0).max()))
                schedule = _frame_schedule(b, frames, cuts=cuts)
                out = packed_replay(m, initial, b, frames, cuts, schedule=schedule)
                values = packed_value(m, b, frames, schedule=schedule)
                motion_error = schedule.actor_motion - schedule.critic_motion
                self.assertIsNone(torch.autograd.grad(values.sum(), b["target_step"],
                                                      retain_graph=True, allow_unused=True)[0])
            else:
                out = train.replay(m, initial, b)
                values = serial_value(m, b)
                motion_error = integrated_steps(out["step"], b["done"]) - integrated_steps(b["target_step"], b["done"])
            outputs = {k: out[k] for k in ("mean", "height", "velocity", "stationary", "step")}
            outputs["values"] = values
            outputs["motion_error"] = motion_error
            loss = sum(x.square().mean() for x in outputs.values())
            grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
            return {k: x.detach() for k, x in outputs.items()}, dict(zip(params, grads))

        for case in ("continuous", "async", "no_frames"):
            with self.subTest(case=case):
                if case == "async":
                    b["done"][[2, 3], 1] = True
                    b["done"][1, 2] = True
                if case == "no_frames":
                    b["fresh"].zero_()
                    b["choice"].zero_()
                    b["critic_choice"].zero_()
                expected, reference = evaluate(False)
                actual, grads = evaluate(True)
                for name, x in expected.items():
                    torch.testing.assert_close(actual[name], x, atol=7e-6, rtol=1e-4, msg=name)
                for name in params:
                    # A masked padding token produces zero gradients. The
                    # online path can instead skip that operation completely.
                    g, ref = grads[name], reference[name]
                    if g is None or ref is None:
                        if g is not ref:
                            self.assertFalse((ref if g is None else g).any(), name)
                    else:
                        torch.testing.assert_close(g, ref, atol=2e-5, rtol=2e-4, msg=name)
