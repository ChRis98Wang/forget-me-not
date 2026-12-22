"""Rollout-only actor updates preserve the ordinary 50 Hz policy and its memory."""
import unittest
from unittest.mock import patch

import torch

from .policy import T1Policy


class FastActorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(372)

    def test_fmn_rollout(self):
        for profile, batch in (("small", 259), ("paper", 4)):
            with self.subTest(profile=profile):
                model = T1Policy(profile, "waypoint", "tof_v25")
                model.enable_fmn_toys()
                a = model.actor
                live = model.initial(batch)
                with torch.no_grad():
                    # Fill the memory bank to exercise long-term replacements.
                    for param in (a.age_rel_map, a.age_offset, a.pose_proj, a.pose_read, a.pose_bias):
                        param.normal_(0, .025)
                    a.odo_gru_candidate_bias.normal_()
                    a.odo_head.weight.mul_(10)
                    cache, flags, readout, _ = a._unpack(live[None])
                    cache.normal_(0, .1)
                    flags.fill_(1.)
                    readout.normal_()
                    _, n, tau, _ = a._split_selection(live)
                    n.fill_(210)
                    tau.copy_(torch.arange(11, 211))
                    a._split_pose(live).normal_(0, .25)
                    live[:, a.state_dim - a.odometer_side_state_dim:].normal_(0, .1)
                    live[:, a.state_dim - 1] = 1.
                reference = live.clone()
                for tick, ids in enumerate((list(range(batch)), [], list(range(0, batch, 2)),
                                            [1, batch - 1], [])):
                    if tick == 3:
                        # Caller resets an environment with a new frame and one without.
                        reference[:2] = 0.
                        live[:2] = 0.
                    fresh = torch.zeros(batch, dtype=torch.bool)
                    fresh[ids] = True
                    obs = (torch.randn(batch, 44), torch.randn(batch, 5),
                           6 * torch.rand(batch, 42, 72), fresh)
                    with torch.no_grad():
                        expected, reference, aux = model.act(*obs, reference)
                    old = live.clone()
                    with patch.object(a, "_backbone_step", wraps=a._backbone_step) as backbone:
                        mean, updated, choice = model.sample_inplace(
                            *obs, live, fresh_ids=ids if tick != 3 else None)
                        sizes = [len(c.args[0]) for c in backbone.call_args_list]
                        self.assertEqual(sum(sizes), len(ids))
                        self.assertTrue(all(s <= 128 for s in sizes))
                    self.assertIs(updated, live)
                    self.assertFalse(mean.requires_grad)
                    self.assertFalse(live.requires_grad)
                    torch.testing.assert_close(mean, expected, atol=5.e-6, rtol=1.e-4)
                    torch.testing.assert_close(live, reference, atol=5.e-6, rtol=1.e-4)
                    torch.testing.assert_close(choice, aux["choice"])
                    self.assertTrue(torch.equal(live[~fresh, :a.cache_state_dim],
                                                old[~fresh, :a.cache_state_dim]))
                    if tick == 1:
                        self.assertFalse(torch.equal(a._split_pose(live), a._split_pose(old)))
