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
