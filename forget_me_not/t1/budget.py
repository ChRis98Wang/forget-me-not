"""Device-aware limits for Torch training alongside independently allocated MJX state."""
import math
from statistics import median

import torch

_MIB = 1 << 20
_GIB = 1 << 30


class CudaBudget:
    """Reserve room for CUDA, JAX and Warp, then cap the native Torch allocator.

    Refresh at phase boundaries. CUDA reports whole-device usage, so other
    processes are charged to this budget too. Later allocations by JAX, Warp
    or other processes are outside Torch's control. This is a soft device
    target, with a 1 GiB buffer for unobserved growth between measurements.
    """

    def __init__(self, device, gib):
        self.device = torch.device(device)
        if self.device.type != "cuda" or not math.isfinite(gib) or gib <= 1:
            raise ValueError("--cuda-budget-gib requires CUDA and a finite budget above 1 GiB")
        if torch.cuda.get_allocator_backend() != "native":
            raise ValueError("--cuda-budget-gib requires the native PyTorch CUDA allocator")
        self.budget_bytes = int(gib * _GIB)
        self._limit = 0
        self.torch_limit_mib = self.outside_mib = 0.

    def _sample(self):
        """Whole-card usage before any cache trim, plus bytes outside Torch."""
        free, total = torch.cuda.mem_get_info(self.device)
        reserved = torch.cuda.memory_reserved(self.device)
        outside = max(0, total - free - reserved)
        return total, total - free, reserved, outside

    def refresh(self):
        total, used, reserved, outside = self._sample()
        self.effective_bytes = min(self.budget_bytes, total)
        limit = self.effective_bytes - outside - _GIB
        self.outside_mib = outside / _MIB
        if limit <= 0:
            raise ValueError(f"CUDA budget exhausted by {self.outside_mib:.0f} MiB outside Torch "
                             "and 1024 MiB safety margin")
        if limit != self._limit:
            torch.cuda.set_per_process_memory_fraction(limit / total, self.device)
            self._limit = limit
            self.torch_limit_mib = limit / _MIB
        # Lowering the allocator cap alone cannot release cached blocks.
        # Keep the cache warm when it already fits.
        if reserved > limit and reserved > torch.cuda.memory_allocated(self.device):
            torch.cuda.empty_cache()
        if used > self.effective_bytes:
            # External allocations can grow while the rollout runs. If releasing
            # idle blocks did not fix an actual overrun, do not start more work.
            _, current, _, _ = self._sample()
            if current > self.effective_bytes:
                raise ValueError(f"CUDA device still uses {current / _MIB:.0f} MiB after cache check "
                                 f"against a {self.effective_bytes / _MIB:.0f} MiB budget")
        return used, outside

    def start_rollout(self):
        self._start_used, self._start_outside = self.refresh()
        torch.cuda.reset_peak_memory_stats(self.device)

    def start_ppo(self):
        self.collect_peak_mib = torch.cuda.max_memory_allocated(self.device) / _MIB
        self._collect_reserved = torch.cuda.max_memory_reserved(self.device)
        self._mid_used, self._mid_outside = self.refresh()
        torch.cuda.reset_peak_memory_stats(self.device)
        self.ppo_base_mib = torch.cuda.memory_allocated(self.device) / _MIB

    def report(self):
        # CUDA's allocator high-water marks include blocks freed before the
        # end of a phase. Combine them with sampled non-Torch usage, never
        # add allocated tensors to total device usage (that counts them twice).
        _, used, _, outside = self._sample()
        reserved = torch.cuda.max_memory_reserved(self.device)
        sampled = max(self._start_used, self._mid_used, used)
        estimate = max(sampled, self._collect_reserved + max(self._start_outside, self._mid_outside),
                       reserved + max(self._mid_outside, outside))
        peak = torch.cuda.max_memory_allocated(self.device) / _MIB
        return dict(cuda_budget_mib=self.budget_bytes / _MIB,
                    effective_budget_mib=self.effective_bytes / _MIB,
                    torch_limit_mib=self.torch_limit_mib, outside_torch_mib=self.outside_mib,
                    collect_peak_mib=self.collect_peak_mib, ppo_base_mib=self.ppo_base_mib,
                    ppo_peak_mib=peak, peak_cuda_mib=max(self.collect_peak_mib, peak),
                    torch_reserved_peak_mib=max(reserved, self._collect_reserved) / _MIB,
                    device_used_mib=used / _MIB, device_sample_max_mib=sampled / _MIB,
                    device_peak_estimate_mib=estimate / _MIB,
                    budget_exceeded=int(sampled > self.effective_bytes),
                    budget_risk=int(estimate > self.effective_bytes))

    def can_fit(self, extra_bytes):
        """Estimate available room for optional allocations after the last refresh."""
        if not self._limit:
            self.refresh()
        allocated = torch.cuda.memory_allocated(self.device)
        return 0 <= extra_bytes <= self._limit - allocated


class BudgetTuner:
    """Try wider intact trajectory batches during ordinary training iterations."""

    def __init__(self, width, limit, tuned=False):
        if not 1 <= width <= limit:
            raise ValueError("Expected 1 <= width <= limit for PPO tuning")
        self.width, self.limit = width, limit
        self.finished = tuned or width == limit
        self.medians = {}
        self._times = []
        self._growth = 0.
        self._per_env = 0.

    def fit_before_update(self, base_mib, limit_mib):
        """Recheck even a tuned choice when the simulator or another process grows."""
        if self._per_env and base_mib + self._per_env * self.width > limit_mib:
            # Only resize full sequences. The optimizer still consumes exactly
            # the same minibatch, even on the first iteration after a change.
            fit = max(1, int((limit_mib - base_mib) / (1.15 * self._per_env)))
            self._finish(fit)
        return self.width

    def _finish(self, safe_limit):
        self.limit = min(self.limit, safe_limit)
        safe = [w for w in self.medians if w <= self.limit]
        self.width = min(safe, key=self.medians.get, default=self.limit)
        self.finished = True
        return self.width

    def observe(self, metrics):
        actual = int(metrics["batch_envs_used"])
        if metrics["batch_retries"] or actual < self.width:
            # A retry mixes several widths and may follow a previously tuned run.
            return self._finish(actual)
        if not metrics["ppo_steps"]:
            return self.width
        growth = max(0., metrics["ppo_peak_mib"] - metrics["ppo_base_mib"])
        self._per_env = growth / actual
        if self.finished:
            return self.width

        # A KL-rejected minibatch still ran its forward/backward pass.
        attempts = metrics["ppo_steps"] + int(bool(metrics.get("kl_stop")))
        self._times.append(metrics["update_s"] / attempts)
        base = metrics["ppo_base_mib"]
        self._growth = max(self._growth, growth)
        if len(self._times) < 4:
            return self.width

        self.medians[self.width] = median(self._times[1:])  # warm up each shape once
        candidate = min(2 * self.width, self.limit)
        # Scale only the transient bytes. Leave 15% over the extrapolated
        # increase for padding, allocator rounding, and different episode cuts.
        projected = base + 1.15 * self._growth * candidate / self.width
        if (candidate == self.width or self._growth <= 0
                or projected > metrics["torch_limit_mib"]):
            return self._finish(self.width)
        self.width = candidate
        self._times = []
        self._growth = 0.
        return self.width
