"""Regression tests for Toy's mutable student rollout and functional replay."""
import unittest

import torch

from . import distill_ppo, train
from .distill_policy import JointStudent
from .packed import packed_replay


class InplaceRolloutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @torch.no_grad()
    def compare(self, profile, sync):
        torch.manual_seed(41)
        model = JointStudent(profile, sync_read=sync)
        a = model.actor
        state = model.initial(3)
        cache, flags, held, _ = a._unpack(state[None])
        cache.normal_(0., .2)
        flags.fill_(1.)
        flags[:, 20] = 0.  # An available long-term slot, force a real choice.
        held.normal_()
        _, n, tau, _ = a._split_selection(state)
        n.fill_(235)
        tau.copy_(torch.arange(36., 236.))
        a._split_pose(state).normal_(0., .05)
        state[:, a.state_dim - 1] = 1.
        if sync:
            state[:, -21:].normal_(0., .01)
        initial = state.clone()
        reference = initial.clone()
        choices, rows, predictions = [], [], []
        for tick, ids in enumerate(([0, 1, 2], [], [0, 2], [1], [], [1, 2])):
            row = dict(proprio=torch.randn(3, 44), command=torch.randn(3, 5),
                       fresh=torch.zeros(3, dtype=torch.bool), depth=.3 + torch.rand(3, 42, 72),
                       done=torch.tensor([False, tick == 2, False]))
            if sync:
                row["depth_age_s"] = torch.rand(3) * .12
            row["fresh"][ids] = True
            expected, reference, choice = train._sample_action(model, row, reference, ids)
            arrivals = ids if tick % 2 else torch.tensor(ids, dtype=torch.long)
            mean, updated, row["choice"] = model.sample_inplace(row, state, arrivals)
            self.assertIs(updated, state)
            torch.testing.assert_close(state, reference, rtol=1.e-4, atol=5.e-6)
            torch.testing.assert_close(mean, expected, rtol=1.e-4, atol=5.e-6)
            choices.append(choice)
            predictions.append(mean)
            rows.append(row)
            state.masked_fill_(row["done"][:, None], 0.)
            reference.masked_fill_(row["done"][:, None], 0.)

        # Neither resets nor later replacements may overwrite the collected
        # decisions or change PPO action probabilities before the first update.
        batch = {k: torch.stack([row[k] for row in rows]) for k in rows[0]}
        self.assertTrue(batch["choice"].any())
        torch.testing.assert_close(batch["choice"], torch.stack(choices))
        mean = torch.stack(predictions)
        replay = packed_replay(model, initial, batch)["mean"]
        torch.testing.assert_close(replay, mean, rtol=1.e-4, atol=5.e-6)
        action, logp = distill_ppo.sample_action(mean, .04)
        recovered = torch.distributions.Normal(replay, .04).log_prob(action).sum(-1)
        torch.testing.assert_close(logp, recovered, atol=1.e-4, rtol=1.e-5)

    def test_replay_and_ppo(self):
        for profile in ("small", "paper"):
            for sync in (False, True):
                with self.subTest(profile=profile, sync=sync):
                    self.compare(profile, sync)

    def test_rejects_grad_state(self):
        model = JointStudent()
        row = dict(proprio=torch.randn(1, 44), command=torch.randn(1, 5),
                   fresh=torch.zeros(1, dtype=torch.bool), depth=torch.zeros(1, 42, 72))
        with self.assertRaisesRegex(ValueError, "detached"):
            model.sample_inplace(row, model.initial(1).requires_grad_(), [])
