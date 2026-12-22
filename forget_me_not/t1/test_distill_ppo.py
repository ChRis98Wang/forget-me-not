"""CPU regression tests for on-policy updates of the joint student."""
import unittest

import torch

from . import distill_ppo as ppo
from . import train
from .distill_aux import MemoryHeads
from .distill_loss import update_student
from .distill_policy import JointStudent


class AdvantageTest(unittest.TestCase):
    def test_only_valid_continuations_bootstrap(self):
        reward = torch.tensor([1., 2., 4., torch.nan, 16., 32.])[:, None]
        values = torch.tensor([2., 2., 2., torch.nan, 2., 2.])[:, None]
        done = torch.tensor([False, True, False, False, False, False])[:, None]
        mask = reward.isfinite()
        adv, target = ppo.gae(reward, values, torch.tensor([8.]), done, mask, .5, 1.)
        torch.testing.assert_close(target[:, 0], torch.tensor([2., 2., 4., 0., 34., 36.]))
        torch.testing.assert_close(adv[:, 0], torch.tensor([0., 0., 2., 0., 32., 34.]))
        done[-1] = True
        _, target = ppo.gae(reward, values, torch.tensor([torch.nan]), done, mask, .5, .5)
        torch.testing.assert_close(target[-2:, 0], torch.tensor([24.5, 32.]))

    def test_fixed_gaussian_before_joint_limits(self):
        mean = torch.randn(5, 12)
        action, logp = ppo.sample_action(mean, .04, torch.Generator().manual_seed(17))
        expected = torch.distributions.Normal(mean, .04).log_prob(action).sum(-1)
        torch.testing.assert_close(logp, expected)
        for invalid in (dict(std=0.), dict(epochs=0), dict(clip=1.), dict(target_kl=-1.),
                        dict(value_weight=torch.nan), dict(max_grad_norm=0.), dict(lam=1.02)):
            with self.assertRaises(ValueError):
                ppo.PPOConfig(**invalid)


class StudentPPOTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(270)
        self.model = m = JointStudent()
        m.critic.requires_grad_(True)
        self.initial = m.initial(3)
        self.optimizer = train.make_optimizer(m, 1.e-5)
        b = self.batch = dict(
            proprio=torch.randn(6, 3, 44), command=torch.randn(6, 3, 5),
            depth=torch.rand(6, 3, 42, 72), fresh=torch.zeros(6, 3, dtype=torch.bool),
            done=torch.zeros(6, 3, dtype=torch.bool), valid=torch.ones(6, 3, dtype=torch.bool),
            choice=torch.zeros(6, 3, m.actor.long_term_length, dtype=torch.bool),
            takeover=torch.zeros(6, 3, dtype=torch.bool), teacher=m.home + .1 * torch.randn(6, 3, 12),
            motion=torch.zeros(6, 3, 3), reward=torch.rand(6, 3), bootstrap=torch.randn(3))
        b["fresh"][[0, 4]] = True
        b["done"][2, 0] = b["fresh"][3, 0] = True
        with torch.no_grad():
            mean = train.replay(m, self.initial, b)["mean"]
            b["action"], b["logp"] = ppo.sample_action(mean, .03)

    def update(self, width=2, **options):
        return update_student(self.model, self.optimizer, self.initial, self.batch, width,
                              delta_weight=.25, ppo=ppo.PPOConfig(**options))

    def test_multi_epoch_full_objective_and_clipping(self):
        m, b = self.model, self.batch
        b.update(terrain_target=torch.rand(6, 3, 324) * .04, contact_target=torch.zeros(6, 3))
        heads = MemoryHeads(m.actor.memory_dim, .02, .05, 0.)
        self.optimizer.add_param_group(dict(params=heads.parameters()))
        critic = m.critic[-1].weight.clone()
        cfg = ppo.PPOConfig(epochs=2, target_kl=0., max_grad_norm=.1)
        stats = update_student(m, self.optimizer, self.initial, b, 2, heads=heads, delta_weight=.25, ppo=cfg)
        self.assertEqual((stats["ppo_epochs"], stats["student_updates"], stats["ppo_samples"]), (2, 2, 18))
        self.assertFalse(torch.equal(m.critic[-1].weight, critic))
        self.assertAlmostEqual(stats["loss"], stats["joint_loss"] + stats["odometer_loss"]
                               + .25 * stats["delta_loss"] + .05 * stats["risk_bce"]
                               + .02 * stats["terrain_loss"] + cfg.weight * stats["ppo_policy_loss"]
                               + cfg.value_weight * stats["ppo_value_loss"], places=5)
        for group in self.optimizer.param_groups:
            norm = torch.stack([p.grad.norm() for p in group["params"] if p.grad is not None]).norm()
            self.assertGreater(float(norm), 0.)
            self.assertLessEqual(float(norm), .10001)
        self.assertIsNone(m.log_std.grad)

    def test_gaps_overlap_and_unequal_splits(self):
        b = self.batch
        b["takeover"][:, 2] = True
        b["valid"][1:4, 1] = False
        b["done"][-1, 0] = True
        b["bootstrap"][[0, 2]] = torch.nan
        for key in ("action", "logp", "reward"):
            b[key][~b["valid"] | b["takeover"]] = torch.nan
            b[key].requires_grad_()
        self.optimizer = train.make_optimizer(self.model, 0.)
        result = self.update(width=3, epochs=1)
        grads = {p: p.grad.clone() for p in self.model.parameters() if p.grad is not None}
        split = self.update(width=1, epochs=1)
        self.assertEqual(result["ppo_samples"], 9)
        self.assertAlmostEqual(result["ppo_reward"], b["reward"].detach().nanmean().item(), places=6)
        self.assertLess(abs(result["ppo_approx_kl"]), 1.e-6)
        for key in result:
            self.assertAlmostEqual(result[key], split[key], delta=2.e-5, msg=key)
        for p, grad in grads.items():
            torch.testing.assert_close(p.grad, grad, atol=2e-5, rtol=2e-4)
        for key in ("action", "logp", "reward"):
            self.assertIsNone(b[key].grad)

    def test_old_policy_mismatch_stops_before_step(self):
        self.batch["logp"] += 1.
        stats = self.update()
        self.assertTrue(stats["ppo_kl_stop"])
        self.assertEqual(stats["ppo_clip_fraction"], 1.)
        self.assertEqual(stats["student_updates"], 0)
        self.assertFalse(self.optimizer.state)

    def test_demonstrations_are_never_ppo_samples(self):
        self.batch["takeover"].fill_(True)
        self.batch["reward"].fill_(torch.nan)
        stats = self.update()
        self.assertEqual((stats["student_updates"], stats["ppo_epochs"], stats["ppo_samples"]), (1, 0, 0))
        self.assertTrue(all(p.grad is None for p in self.model.critic.parameters()))


if __name__ == "__main__":
    unittest.main()
