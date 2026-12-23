"""Student navigation DR cannot alter the teacher, clock, or unrelated lanes."""
import unittest

import torch

from .distill_navigation import NavigationBias


class NavigationTest(unittest.TestCase):
    def test_independent_seed_resets_and_domain_scaling(self):
        intensity = torch.tensor([0., .2, 1., 1.])
        before = torch.random.get_rng_state()
        dr = NavigationBias(123, intensity)
        ref = NavigationBias(123, torch.ones_like(intensity))
        torch.testing.assert_close(torch.random.get_rng_state(), before)
        torch.testing.assert_close(dr.error, intensity[:, None] * ref.error)
        self.assertTrue((dr.error.abs() <= dr.limits).all())
        old = dr.error.clone()
        dr.reset(torch.tensor([True, True, False, False]), torch.ones_like(intensity))
        torch.testing.assert_close(dr.error[2:], old[2:])
        self.assertFalse(torch.equal(dr.error[:2], old[:2]))

    def test_heading_rotation_and_distance_clipping(self):
        dr = NavigationBias(1, torch.ones(2))
        dr.error[:] = torch.tensor([[0., 0., torch.pi / 2], [-.02, 0., 0.]])
        command = torch.tensor([[1., 0., 0., 1., 18.], [5., 0., 1., 0., 4.]])
        teacher = command.clone()
        measured = dr(command)
        torch.testing.assert_close(teacher, command)
        torch.testing.assert_close(measured[0], torch.tensor([0., -1., -1., 0., 18.]))
        torch.testing.assert_close(measured[1], teacher[1])

    def test_exposure_stats_count_holds(self):
        from .distill_rollout import _exposure_stats
        age = torch.tensor([[.06, .12], [.08, .52]])
        result = _exposure_stats(age, torch.tensor([[True, False], [False, False]]), .02)
        self.assertAlmostEqual(float(result["dr_tof_fresh_hz"]), 12.5)
        self.assertAlmostEqual(float(result["dr_tof_age_ms_max"]), 520.)
        self.assertAlmostEqual(float(result["dr_tof_age_ms_mean"]), 195., places=4)
        self.assertEqual(float(result["dr_tof_timeout_share"]), .25)
