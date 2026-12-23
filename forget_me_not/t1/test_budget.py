"""CUDA accounting and PPO tuning with synthetic device counters."""
import unittest
from unittest.mock import patch

import torch

from .budget import BudgetTuner, CudaBudget

GIB = 1 << 30


class CudaBudgetTest(unittest.TestCase):
    def setUp(self):
        self.cuda = self.enterContext(patch("forget_me_not.t1.budget.torch.cuda"))
        self.cuda.get_allocator_backend.return_value = "native"
        self.cuda.mem_get_info.return_value = (13 * GIB, 24 * GIB)
        self.cuda.memory_reserved.return_value = 8 * GIB
        self.cuda.memory_allocated.return_value = 5 * GIB

    def test_refresh_only_charges_non_torch_memory_once(self):
        budget = CudaBudget("cuda:2", 20)
        budget.refresh()
        self.assertEqual((budget.torch_limit_mib, budget.outside_mib), (16 * 1024, 3 * 1024))
        self.cuda.set_per_process_memory_fraction.assert_called_once_with(16 / 24, torch.device("cuda:2"))
        self.assertTrue(budget.can_fit(11 * GIB))
        self.assertFalse(budget.can_fit(11 * GIB + 1))
        self.cuda.memory_allocated.return_value = 7 * GIB
        self.assertFalse(budget.can_fit(11 * GIB))
        self.cuda.mem_get_info.return_value = (9 * GIB, 24 * GIB)
        budget.refresh()
        self.assertEqual((budget.torch_limit_mib, budget.outside_mib), (12 * 1024, 7 * 1024))
        self.cuda.set_per_process_memory_fraction.assert_called_with(12 / 24, torch.device("cuda:2"))
        self.assertTrue(budget.can_fit(5 * GIB))
        self.assertFalse(budget.can_fit(5 * GIB + 1))
        self.cuda.empty_cache.assert_not_called()

    def test_reclaim_idle_blocks_on_pressure_and_cap_at_device_size(self):
        budget = CudaBudget("cuda", 32)
        budget.refresh()
        self.assertEqual(budget.torch_limit_mib, 20 * 1024)
        self.cuda.mem_get_info.return_value = (0, 24 * GIB)
        budget.refresh()
        self.cuda.empty_cache.assert_called_once()
        self.assertEqual(budget.torch_limit_mib, 7 * 1024)
        self.assertTrue(budget.can_fit(2 * GIB))
        self.cuda.memory_allocated.return_value = 8 * GIB
        self.assertFalse(budget.can_fit(0))

    def test_phase_peaks_distinguish_sampled_pressure_from_estimate(self):
        budget = CudaBudget("cuda:2", 20)
        budget.start_rollout()  # whole card 11, outside 3
        self.cuda.max_memory_allocated.return_value = 15 * GIB
        self.cuda.max_memory_reserved.return_value = 16 * GIB
        self.cuda.mem_get_info.return_value = (11 * GIB, 24 * GIB)  # now 13, outside 5
        budget.start_ppo()
        self.assertEqual(budget.ppo_base_mib, 5 * 1024)
        self.assertEqual(budget.torch_limit_mib, 14 * 1024)
        self.cuda.max_memory_allocated.return_value = 12 * GIB
        self.cuda.max_memory_reserved.return_value = 14 * GIB
        self.cuda.mem_get_info.return_value = (12 * GIB, 24 * GIB)
        row = budget.report()
        self.assertEqual(row["peak_cuda_mib"], 15 * 1024)
        self.assertEqual(row["torch_reserved_peak_mib"], 16 * 1024)
        self.assertEqual(row["device_used_mib"], 12 * 1024)
        self.assertEqual(row["device_sample_max_mib"], 13 * 1024)
        self.assertEqual(row["device_peak_estimate_mib"], 21 * 1024)
        self.assertEqual((row["budget_exceeded"], row["budget_risk"]), (0, 1))
        self.assertEqual(self.cuda.reset_peak_memory_stats.call_count, 2)
        self.cuda.mem_get_info.return_value = (3 * GIB, 24 * GIB)
        self.assertEqual(budget.report()["budget_exceeded"], 1)

    def test_persistent_whole_card_overrun_blocks_next_phase(self):
        budget = CudaBudget("cuda", 20)
        self.cuda.mem_get_info.return_value = (3 * GIB, 24 * GIB)
        with self.assertRaisesRegex(ValueError, "20480 MiB budget"):
            budget.start_rollout()
        self.cuda.empty_cache.assert_called_once()
        self.cuda.reset_peak_memory_stats.assert_not_called()
        self.cuda.mem_get_info.side_effect = [(3 * GIB, 24 * GIB), (6 * GIB, 24 * GIB)]
        budget.start_rollout()
        self.cuda.reset_peak_memory_stats.assert_called_once()

    def test_budget_above_physical_capacity(self):
        self.cuda.mem_get_info.return_value = (5 * GIB, 16 * GIB)
        self.cuda.max_memory_reserved.return_value = 9 * GIB
        self.cuda.max_memory_allocated.return_value = 8 * GIB
        budget = CudaBudget("cuda", 20)
        budget.start_rollout()
        budget.start_ppo()
        row = budget.report()
        self.assertEqual((row["cuda_budget_mib"], row["effective_budget_mib"]), (20480, 16384))
        self.assertEqual(row["torch_limit_mib"], 12288)
        self.assertEqual(row["budget_risk"], 0)

    def test_invalid_backend_budget_and_no_room(self):
        for device, gib in (("cpu", 20), ("cuda", 1), ("cuda", float("inf")), ("cuda", float("nan"))):
            with self.subTest(device=device, gib=gib), self.assertRaises(ValueError):
                CudaBudget(device, gib)
        with self.assertRaisesRegex(ValueError, "exhausted"):
            CudaBudget("cuda", 4).refresh()
        self.cuda.get_allocator_backend.return_value = "cudaMallocAsync"
        with self.assertRaisesRegex(ValueError, "native"):
            CudaBudget("cuda", 20)
        self.cuda.set_per_process_memory_fraction.assert_not_called()


class BudgetTunerTest(unittest.TestCase):
    def measure(self, tuner, width, per_attempt, steps=8, stop=0, growth=1000, limit=17000):
        self.assertEqual(tuner.width, width)
        for duration in (50., per_attempt, 100., per_attempt):
            next_width = tuner.observe(dict(batch_envs_used=width, batch_retries=0,
                                            ppo_steps=steps, kl_stop=stop, update_s=duration * (steps + stop),
                                            ppo_peak_mib=4000 + growth, ppo_base_mib=4000, torch_limit_mib=limit))
        return next_width

    def test_normalize_work_across_kl_stops_and_ignore_zero_updates(self):
        tuner = BudgetTuner(32, 256)
        for _ in range(6):
            self.assertEqual(tuner.observe(dict(batch_envs_used=32, batch_retries=0, ppo_steps=0)), 32)
        self.assertEqual(self.measure(tuner, 32, 1.2, steps=1, stop=1), 64)
        self.assertEqual(self.measure(tuner, 64, 1.0), 128)
        self.assertEqual(self.measure(tuner, 128, .8, steps=1, stop=1), 256)
        self.assertEqual(self.measure(tuner, 256, .9), 128)
        self.assertTrue(tuner.finished)
        self.assertAlmostEqual(tuner.medians[128], .8)

    def test_stop_before_projected_peak_exceeds_headroom(self):
        tuner = BudgetTuner(32, 256)
        self.assertEqual(self.measure(tuner, 32, .8), 64)
        self.assertEqual(self.measure(tuner, 64, .9, growth=6000), 32)
        self.assertTrue(tuner.finished)
        self.assertEqual(tuner.limit, 64)

    def test_retry_retires_larger_widths_even_after_resume(self):
        tuner = BudgetTuner(32, 256)
        self.measure(tuner, 32, 1.)
        self.assertEqual(tuner.observe(dict(batch_retries=2, batch_envs_used=16)), 16)
        self.assertTrue(tuner.finished)
        self.assertEqual(tuner.limit, 16)
        self.assertNotIn(64, tuner.medians)
        tuner = BudgetTuner(128, 256, tuned=True)
        self.assertEqual(tuner.observe(dict(batch_retries=1, batch_envs_used=64)), 64)
        self.assertEqual(tuner.limit, 64)

    def test_preflight_shrinks_already_tuned_width_before_oom(self):
        tuner = BudgetTuner(128, 256, tuned=True)
        self.assertEqual(tuner.fit_before_update(5000, 16000), 128)
        tuner.observe(dict(batch_envs_used=128, batch_retries=0, ppo_steps=8,
                           ppo_base_mib=5000, ppo_peak_mib=13000))
        self.assertEqual(tuner.fit_before_update(5000, 16000), 128)
        width = tuner.fit_before_update(5000, 10000)
        self.assertTrue(0 < width < 128)
        self.assertLessEqual(5000 + 8000 * width / 128 * 1.15, 10000)
        self.assertEqual(tuner.fit_before_update(5000, 16000), width)
        self.assertEqual(tuner.fit_before_update(5000, 5001), 1)

    def test_single_width_and_non_power_of_two_limit(self):
        self.assertTrue(BudgetTuner(4, 4).finished)
        tuner = BudgetTuner(32, 48)
        self.assertEqual(self.measure(tuner, 32, .8), 48)
        self.assertEqual(self.measure(tuner, 48, .6), 48)
        self.assertTrue(tuner.finished)
