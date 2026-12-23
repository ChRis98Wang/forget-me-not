"""Preparation goals retain orientation and reuse only eligible outbound paths."""
import math
import unittest

import torch

from .precision_memory_legs import choose


def batch(n, device):
    yaw = torch.linspace(-math.pi, math.pi, n, device=device)
    pos = torch.stack((yaw + 5., yaw - 3.), -1)
    fwd = torch.stack((yaw.cos(), yaw.sin()), -1)
    hit = torch.ones(n, dtype=torch.bool, device=device)
    state = dict(leg_origin=pos - 1.2*fwd, initial_blind=~hit, return_leg=~hit)
    sampled = (pos + 2.*fwd, yaw+.2, torch.full_like(yaw, 2.), torch.full_like(yaw, 10.), ~hit)
    return state, hit, pos, yaw, sampled


class MemoryLegs(unittest.TestCase):
    def test_untouched_levels_preserve_goals_and_generator(self):
        state, hit, pos, yaw, sampled = batch(5, "cpu")
        rng = torch.Generator().manual_seed(41)
        before = rng.get_state()
        for level in (0, 1, *range(4, 10)):
            result = choose(level, state, hit, pos, yaw, sampled, .2, rng)
            for previous, new in zip(sampled, result[:5]):
                self.assertIs(previous, new)
            self.assertFalse(result[-1].any())
        torch.testing.assert_close(before, rng.get_state())

    def test_rates_origin_heading_deadline_and_single_return(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for level, rate in ((2, .25), (3, .40)):
                with self.subTest(device=device, level=level):
                    state, hit, pos, yaw, sampled = batch(4096, device)
                    before = {k: v.clone() for k, v in state.items()}
                    rng = torch.Generator(device=device).manual_seed(91)
                    result = choose(level, state, hit, pos, yaw, sampled, .2, rng)
                    goal, heading, length, seconds, blind, mask = result
                    reference = torch.Generator(device=device).manual_seed(91)
                    expected = torch.rand(hit.shape, device=device, generator=reference) < rate
                    torch.testing.assert_close(mask, expected)
                    torch.testing.assert_close(goal[mask], state["leg_origin"][mask])
                    torch.testing.assert_close(heading[mask], yaw[mask])
                    torch.testing.assert_close(length[mask], torch.full_like(length[mask], 1.2))
                    torch.testing.assert_close(seconds[mask], torch.full_like(seconds[mask], 8.))
                    self.assertTrue(blind[mask].all())
                    for raw, value in zip(sampled, result[:5]):
                        torch.testing.assert_close(value[~mask], raw[~mask])
                    for k in before:
                        torch.testing.assert_close(before[k], state[k])
                    state["return_leg"] = mask
                    next_mask = choose(level, state, hit, pos, yaw, sampled, .2, rng)[-1]
                    self.assertFalse((mask & next_mask).any())

    def test_excludes_unfinished_blind_reversed_and_stationary_rows(self):
        state, hit, pos, yaw, sampled = batch(512, "cpu")
        hit[::4] = False
        state["initial_blind"][1::4] = True
        yaw[2::4] += math.pi
        state["leg_origin"][3::4] = pos[3::4]
        result = choose(3, state, hit, pos, yaw, sampled, .2, torch.Generator().manual_seed(12))
        self.assertFalse(result[-1].any())
        for raw, value in zip(sampled, result[:5]):
            torch.testing.assert_close(value, raw)
