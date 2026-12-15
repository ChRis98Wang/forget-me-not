"""Checks on actual upstream memory, sequence replay, and the T1 sensor contract."""
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from . import depth, train
from .env import T1Env
from .policy import T1Policy, _preset


class PolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(8)
        self.m = T1Policy()

    def test_packaged_config_and_paper_model(self):
        f = Path(__file__).parent / "assets" / "stones_actor.yaml"
        self.assertEqual(yaml.safe_load(f.read_text()), _preset())
        model = T1Policy("paper")
        a = model.actor
        self.assertEqual((a.num_layers, a.d_model, a.recent_length, a.long_term_length), (6, 256, 40, 160))
        self.assertEqual((a.selection, a.pose_code, a.odometer_input_dim), ("attention_score", "logit+read", 44))
        obs = train.stack_obs([T1Env().reset()], "cpu")
        y, _, aux = train._act(model, obs, model.initial(1))
        self.assertEqual(y.shape, (1, 12))
        self.assertEqual(aux["height"].shape, (1, 81))

    def test_stones_visible_at_reset(self):
        # Reproject physical depths onto the two nearest tile tops.
        rays, lengths = depth._rays(depth.PITCH_DEG)
        for seed in range(8):
            e = T1Env(terrain="stones", seed=seed)
            obs = e.reset()
            points = obs["pose"][:3] + depth.MOUNT + rays * (lengths * obs["depth"].ravel())[:, None]
            for tile in e.boxes[2:4]:
                inside = (np.abs(points[:, :2] - tile[:2]) < tile[2:4]).all(-1)
                self.assertGreater(np.sum(inside & (np.abs(points[:, 2] - tile[4]) < 1.e-5)), 10)

    @torch.no_grad()
    def test_replacement_and_partial_batches(self):
        # Two environments with different camera clocks; only actual frames count.
        a = self.m.actor
        s = self.m.initial(2)
        obs = train.stack_obs([T1Env().reset(), T1Env().reset()], "cpu")
        for t in range(201):
            obs["fresh"] = torch.tensor([True, t % 6 == 0])
            _, s, _ = train._act(self.m, obs, s)
        _, count, tau, scores = a._split_selection(s)
        self.assertEqual(count.tolist(), [201, 34])
        self.assertEqual((tau > 0).sum(-1).tolist(), [200, 34])
        self.assertEqual(tau[0, -40:].tolist(), list(range(162, 202)))
        self.assertTrue(torch.isfinite(scores).all() and scores[0, :160].min() > 0)
        self.assertFalse((tau[1, :160] > 0).any())
        # Explicitly make the leaving frame the weakest entry, then strongest.
        offset = a.backbone_state_dim + 1 + a.memory_length
        s[0, offset:offset + 160] = 10.
        s[0, offset + 160] = 0.
        _, _, aux = train._act(self.m, obs, s)
        self.assertFalse(aux["choice"].any())
        s[0, offset + 160] = 100.
        _, _, aux = train._act(self.m, obs, s)
        self.assertEqual(aux["choice"].sum().item(), 1)
        # PPO replay must respect its rollout even with new scores.
        _, replayed, _ = train._act(self.m, obs, s, torch.zeros_like(aux["choice"]))
        self.assertTrue(torch.equal(a._split_selection(replayed)[2][:, :160], tau[:, :160]))

    def test_temporal_gradient_and_odo_isolation(self):
        obs = train.stack_obs([T1Env().reset()], "cpu")
        before = obs["depth"].clone().requires_grad_()
        _, state, _ = train._act(self.m, dict(obs, depth=before), self.m.initial(1))
        _, _, aux = train._act(self.m, obs, state)
        aux["height"].square().mean().backward()
        self.assertGreater(before.grad.abs().sum(), 0.)
        # Concatenating GRU and TXL states makes autograd materialize zeros
        # even for a detached side branch. Check the gradient, not allocation.
        for name, parameter in self.m.actor.named_parameters():
            if name.startswith("odo_") and parameter.grad is not None:
                self.assertFalse(parameter.grad.any(), name)
        # No reference velocity, command, or depth goes through the side GRU.
        with torch.no_grad():
            _, _, changed = train._act(self.m, dict(obs, command=-obs["command"], depth=obs["depth"] * .5), state)
            torch.testing.assert_close(changed["step"], aux["step"])

    def test_host_arrivals_match_independent_sequences(self):
        # A synchronized rollout becomes asynchronous when one robot resets.
        # Compare both recurrent gradients and values to separate policy calls.
        frames = torch.tensor([[1, 1, 1], [0, 0, 0], [0, 1, 0], [1, 0, 1]], dtype=torch.bool)
        p, c = torch.randn(4, 3, 44), torch.randn(4, 3, 3)
        depth = torch.rand(4, 3, 42, 72, requires_grad=True)

        def unroll(rows, host_ids):
            state = self.m.initial(len(rows))
            actions = []
            for t, fresh in enumerate(frames[:, rows]):
                old = state.detach().clone()
                ids = fresh.nonzero().flatten().tolist() if host_ids else None
                mean, nxt, aux = self.m.act(p[t, rows], c[t, rows], depth[t, rows], fresh,
                                            state, fresh_ids=ids)
                torch.testing.assert_close(state, old)
                actions.append(torch.cat((mean, aux["height"], aux["step"]), -1))
                state = nxt
            return torch.stack(actions, 1), state

        batched = unroll([0, 1, 2], True)
        singles = [unroll([i], False) for i in range(3)]
        separate = tuple(torch.cat(group) for group in zip(*singles))
        torch.testing.assert_close(batched, separate)
        variables = (depth, self.m.actor.layers[0].v_proj.weight, self.m.actor.odo_head.weight)
        g, reference = [torch.autograd.grad(x.square().mean(), variables) for x, _ in (batched, separate)]
        torch.testing.assert_close(g, reference)
        self.assertFalse(g[0][~frames].any())
        self.assertGreater(g[0][frames].abs().sum().item(), 0.)

    def test_stale_tick_does_not_pin_backbone_cache(self):
        # A small view saved for the GRU or action head would hold all 200
        # entries until backward, even on a tick with no new image.
        state = self.m.initial(2).requires_grad_()
        saved = set()

        def pack(x):
            saved.add(x.untyped_storage().data_ptr())
            return x

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda x: x):
            _, nxt, _ = self.m.act(torch.zeros(2, 44), torch.zeros(2, 3), torch.zeros(2, 42, 72),
                                   torch.zeros(2, dtype=torch.bool), state, fresh_ids=[])
        self.assertNotIn(state.untyped_storage().data_ptr(), saved)
        self.assertNotIn(nxt.untyped_storage().data_ptr(), saved)

    def test_replay_done_boundary_and_ppo_update(self):
        stream = train.Stream.start(self.m, 2, dict(terrain="stones"), 27)
        stream.envs[0].max_steps = 3
        initial, b = train.collect(self.m, stream, 13)
        self.assertTrue(b["done"][2, 0])
        self.assertEqual(b["fresh"].sum(0).tolist(), [5, 3])
        self.assertFalse(b["target_step"][3, 0].any())
        self.assertFalse(stream.state.requires_grad)
        with torch.no_grad():
            output = train.replay(self.m, initial, b)
            logp = train._distribution(self.m, output["mean"]).log_prob(b["raw"]).sum(-1)
            torch.testing.assert_close(logp, b["old_logp"])
            # A time limit receives its final-state bootstrap but no future episode's reward.
            expected = b["reward"][2, 0] + .99 * b["bootstrap"][2, 0]
            torch.testing.assert_close(b["returns"][2, 0], expected)
        weights = [self.m.actor.module[-1].weight, self.m.actor.odo_head.weight,
                   self.m.actor.layers[0].v_proj.weight, self.m.critic[-1].weight]
        before = [w.detach().clone() for w in weights]
        metrics = train.update(self.m, train.make_optimizer(self.m, 1.e-4), initial, b, 2)
        self.assertTrue(np.isfinite(list(metrics.values())).all())
        self.assertTrue(all(not torch.equal(w, old) for w, old in zip(weights, before)))
