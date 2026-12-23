"""K/V remains an ephemeral derivative of the normal FMN hidden state."""
import unittest
from unittest.mock import Mock, patch

import torch

from . import train
from .fmn_value import online_value
from .policy import T1Policy
from .rollout_kv import RolloutKV


class RolloutKVTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(8467)

    @torch.no_grad()
    def _check(self, profile, n, device):
        model = T1Policy(profile, "waypoint", "tof_v25")
        model.enable_fmn_toys()
        model.to(device)
        for bank in (model.actor, model.critic):
            is_actor = bank is model.actor
            live = model.initial(n) if is_actor else bank.initial_state(n)[0]
            cache, flags, held, _ = bank._unpack(live[None])
            cache.normal_(0., .1)
            held.normal_(0., .1)
            flags.fill_(1.)
            _, count, tau, scores = bank._split_selection(live)
            count.fill_(200)
            tau.copy_(torch.arange(1, 201, device=device))
            scores.fill_(.5)
            # Force promotion on even rows and rejection on odd rows.
            scores[::2, bank.long_term_length] = 3.
            scores[1::2, bank.long_term_length] = 0.
            bank._split_pose(live).normal_(0., .25)
            for p in (bank.pose_proj, bank.pose_read, bank.pose_bias):
                p.normal_(0., .025)
            if bank.age_rel:
                bank.age_offset.normal_(0., .015)
                bank.age_rel_map.normal_(0., .02)
            reference = live.clone()
            kv = RolloutKV(bank, live)
            # Force multi-chunk sparse, full and uneven tail updates on
            # either device on both sides of a partial environment reset.
            kv.chunk = min(kv.chunk, max(1, n // 3))
            self.assertEqual(kv.nbytes(bank, n), sum(t.numel() * t.element_size()
                                                     for t in (kv.table, kv.slots, *kv.relative)))
            expected_ids = kv.slots.clone()
            all_rows = torch.arange(n, device=device)
            # Synchronised arrivals, a held frame, a sparse tick and a
            # reset on only one robot while its neighbours keep their banks.
            for tick, ids in enumerate((all_rows, all_rows[:0], all_rows[1::2],
                                        all_rows[:2], all_rows[::3], all_rows)):
                if tick == 3:
                    reset = all_rows[:1]
                    reference[reset] = live[reset] = 0.
                    kv.reset(reset)
                fresh = torch.zeros(n, dtype=torch.bool, device=device)
                fresh[ids] = True
                obs = dict(proprio=torch.randn(n, 44, device=device), command=torch.randn(n, 5, device=device),
                           depth=torch.rand(n, 42, 72, device=device) * 6., fresh=fresh,
                           height=torch.randn(n, 81, device=device), velocity=torch.randn(n, 3, device=device))
                if is_actor:
                    args = (obs["proprio"], obs["command"], obs["depth"], fresh)
                    y, _, chosen = model.sample_inplace(*args, reference, ids)
                    z, _, actual = model.sample_inplace(*args, live, ids, kv=kv)
                else:
                    step = .01 * torch.randn(n, 3, device=device)
                    if tick == 2:
                        old = kv.slots.clone()
                        peek, _, _ = online_value(model, obs, live, step, ids, peek=True, kv=kv)
                        torch.testing.assert_close(old, kv.slots)
                    y, _, chosen = online_value(model, obs, reference, step, ids)
                    z, _, actual = online_value(model, obs, live, step, ids, kv=kv)
                    if tick == 2:
                        torch.testing.assert_close(z, peek, atol=2.e-5, rtol=2.e-4)
                if tick == 0:
                    self.assertTrue(chosen[::2].any(-1).all())
                    self.assertFalse(chosen[1::2].any())
                torch.testing.assert_close(z, y, atol=2.e-5, rtol=2.e-4)
                torch.testing.assert_close(live, reference, atol=2.e-5, rtol=2.e-4)
                torch.testing.assert_close(actual, chosen)
                torch.testing.assert_close(kv.slots.sort(1).values, expected_ids)

    def test_both_banks(self):
        self._check("paper", 4, "cpu")
        self._check("small", 131, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for device cache parity")
    def test_cuda(self):
        self._check("paper", 16, "cuda")

    @torch.no_grad()
    def test_head_layout_flattens_without_copying_the_bank(self):
        model = T1Policy("small", "waypoint")
        bank, live = model.actor, model.initial(5)
        cache = bank._unpack(live[None])[0].normal_()
        kv = RolloutKV(bank, live)
        ids = torch.tensor([0, 2, 4])
        rows = kv.rows(bank, ids)
        for i, block in enumerate(bank.layers):
            token = torch.randn(len(ids), 1, bank.d_model)
            keys, values, _ = rows.project(i, token)
            inputs = torch.cat((block.attention_norm(cache[ids, i]), token), 1)
            for tensor, projection in ((keys, block.k_proj), (values, block.v_proj)):
                torch.testing.assert_close(tensor.flatten(2), projection(inputs))
                # view() would fail if a time-major reorder was still needed.
                tensor.transpose(1, 2).view(len(ids) * block.num_heads, -1, block.head_dim)

    def test_cache_is_rollout_only(self):
        model = T1Policy("small", "waypoint", "tof_v25")
        model.enable_fmn_toys()
        before = tuple(model.state_dict())
        kv = RolloutKV(model.actor, model.initial(2))
        self.assertEqual(before, tuple(model.state_dict()))
        self.assertFalse(kv.table.requires_grad)
        rows = torch.arange(2)
        with self.assertRaisesRegex(RuntimeError, "differentiable"):
            kv.rows(model.actor, rows)
        with torch.no_grad():
            with self.assertRaisesRegex(RuntimeError, "Rebuild"):
                kv.rows(model.critic, rows)
            model.actor.layers[0].k_proj.weight.mul_(.9)
            with self.assertRaisesRegex(RuntimeError, "Rebuild"):
                kv.rows(model.actor, rows)

    def test_critic_only_cache_under_pressure_with_a_partial_reset(self):
        model = T1Policy("small", "waypoint", "tof_v25")
        model.enable_fmn_toys()
        cfg = dict(terrain="toys", camera="tof_v25", stable=True, command_mode="waypoint")
        stream = train.Stream.start(model, 3, cfg, 733)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 7
        budget = Mock()
        budget.can_fit.side_effect = [True, False]
        initial, batch = train.collect(model, stream, 18, compact=True, kv_budget=budget)
        self.assertTrue(batch["done"][:, 1].any())
        self.assertEqual(stream.kv_mib, RolloutKV.nbytes(model.critic, 3) / 2**20)
        with torch.no_grad():
            torch.testing.assert_close(train.packed_value(model, batch), batch["value"], atol=1.e-5, rtol=1.e-4)
            dist = train._distribution(model, train.packed_replay(model, initial, batch)["mean"])
            torch.testing.assert_close(dist.log_prob(batch["raw"]).sum(-1), batch["old_logp"],
                                       atol=3.e-5, rtol=1.e-5)

    def test_collect_and_replay_across_ppo_and_cache_fallback(self):
        model = T1Policy("small", "waypoint", "tof_v25")
        model.enable_fmn_toys()
        cfg = dict(terrain="toys", camera="tof_v25", stable=True, command_mode="waypoint")
        stream = train.Stream.start(model, 3, cfg, 733)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 7
        optimizer = train.make_optimizer(model, 1.e-5)
        budget = Mock()
        budget.can_fit.return_value = True
        # Each rollout must project its *own* starting tokens with current weights.
        for _ in range(2):
            initial, batch = train.collect(model, stream, 18, compact=True, kv_budget=budget)
            self.assertGreater(stream.kv_mib, 0.)
            self.assertTrue(batch["done"][:, 1].any())
            with torch.no_grad():
                mean = train.packed_replay(model, initial, batch)["mean"]
                logp = train._distribution(model, mean).log_prob(batch["raw"]).sum(-1)
                torch.testing.assert_close(logp, batch["old_logp"], atol=3.e-5, rtol=1.e-5)
                torch.testing.assert_close(train.packed_value(model, batch), batch["value"],
                                           atol=1.e-5, rtol=1.e-4)
            train.update(model, optimizer, initial, batch, 1, 2, packed=True)
            self.assertIsNotNone(model.actor.layers[0].k_proj.weight.grad)
            self.assertIsNotNone(model.critic.layers[0].k_proj.weight.grad)
        with patch.object(RolloutKV, "__init__", side_effect=torch.cuda.OutOfMemoryError):
            train.collect(model, stream, 7, compact=True, kv_budget=budget)
        self.assertEqual(stream.kv_mib, 0.)
        budget.can_fit.return_value = False
        with patch.object(RolloutKV, "__init__", side_effect=AssertionError):
            train.collect(model, stream, 7, compact=True, kv_budget=budget)
        self.assertEqual(stream.kv_mib, 0.)
