"""Supervised pre-contact replay must never cross a reset or reach the live actor."""
from importlib.util import find_spec
from unittest import TestCase, skipUnless

import torch

from . import distill, distill_scale, train
from .distill_loss import _precision_batch, update_student
from .distill_policy import JointStudent


def labels(t=12, n=3):
    flag = torch.zeros(t, n, dtype=torch.bool)
    return dict(valid=~flag, takeover=flag.clone(), done=flag.clone(),
                toy_events=flag.long(), toy_contact_s=flag.float(),
                episode_peak_toy_force_n=flag.float())


class FocusTest(TestCase):
    def test_before_event_only_and_no_double_counting(self):
        b = labels()
        b["toy_events"][7] = 1
        b["toy_contact_s"][7] = .02
        b["episode_peak_toy_force_n"][7:] = 60.
        b["takeover"][:, 1] = True
        b["episode_peak_toy_force_n"][8:, 2] = 61.
        b["toy_contact_s"][8, 2] = .02
        b["episode_peak_toy_force_n"].requires_grad_()
        out = _precision_batch(b, 36)
        expected = torch.ones(12, 3)
        expected[1:7, 0] = 2.
        expected[1, 2] = 2.
        expected[2:7, 2] = 3.
        torch.testing.assert_close(out["precision_focus"], expected / expected.mean())
        self.assertFalse(out["precision_focus"].requires_grad)
        self.assertEqual(out["precontact"].sum(), 12)
        self.assertEqual(out["prehard"].sum(), 5)
        self.assertFalse(out["precontact"][7:].any())

    def test_reset_invalid_and_authority_boundaries(self):
        b = labels()
        b["toy_events"][6] = 1
        b["toy_contact_s"][6] = .02
        b["done"][2, 0] = True
        b["valid"][2, 1] = False
        b["takeover"][2, 2] = True
        b["done"][6] = True  # terminal impact still has earlier actions
        out = _precision_batch(b, 35)
        self.assertTrue(out["precontact"][3:6].all())
        self.assertEqual(out["precontact"].sum(), 9)
        self.assertEqual(out["precision_focus"][2, 1], 0.)
        self.assertAlmostEqual(out["precision_focus"].sum().item(), 35., places=4)
        # A high episode peak carried over into a new rollout is not a new impact.
        b = labels()
        b["episode_peak_toy_force_n"].fill_(130.)
        self.assertFalse(_precision_batch(b, 36)["precontact"].any())
        b = labels(1, 1)
        self.assertEqual(_precision_batch(b, 1)["precision_focus"].item(), 1.)
        del b["toy_events"]
        with self.assertRaisesRegex(ValueError, "toy_events"):
            _precision_batch(b, 1)

    def test_flags_are_training_only_and_forwarded_by_sizer(self):
        base = ["--toy-root", ".", "--teacher", "test.pt"]
        self.assertIsNone(distill.options(base).precision_distill)
        self.assertFalse(distill.options(base + ["--no-precision-distill"]).precision_distill)
        self.assertTrue(distill.options(base + ["--precision-distill"]).precision_distill)
        for option in (["--eval-teacher"], ["--ppo-from", "old.pt"]):
            with self.assertRaises(SystemExit):
                distill.options(base + option + ["--precision-distill"])
        args = distill_scale._arguments(["--toy-root", ".", "--from-run", ".", "--out",
                                         "does-not-exist-precision-test", "--precision-distill", "--plateau-assist"])
        cfg = vars(distill.options(base + ["--preset", "trot-precision"]))
        for probe in (True, False):
            cmd = distill_scale._command(args, cfg, args.out, 2048, 9000, probe=probe)
            self.assertIn("--precision-distill", cmd)
            self.assertIn("--plateau-assist", cmd)

    @skipUnless(find_spec("t1") and find_spec("qyro_t1"), "Needs a Toy checkout")
    def test_precision_gradients_match_across_splits(self):
        torch.manual_seed(195)
        m = JointStudent()
        opt = train.make_optimizer(m, 0.)
        initial = m.initial(3)
        b = labels(8, 3)
        b.update(proprio=torch.randn(8, 3, 44), command=torch.randn(8, 3, 5),
                 depth=torch.rand(8, 3, 42, 72), fresh=torch.zeros_like(b["done"]),
                 swing=torch.rand(8, 3, 4) > .5,
                 choice=torch.zeros(8, 3, m.actor.long_term_length, dtype=torch.bool),
                 teacher=m.home + torch.randn(8, 3, 12) * .08, motion=torch.zeros(8, 3, 3))
        b["fresh"][[0, 5]] = True
        b["takeover"][:, 2] = True
        b["valid"][:, 1] = False
        b["teacher"][:, 1] = torch.nan
        b["teacher"].requires_grad_()
        b["toy_events"][6] = 1
        b["toy_contact_s"][6] = .02
        b["episode_peak_toy_force_n"][6:] = 90.
        def run(width):
            return update_student(m, opt, initial, b, width, swing_weight=2.,
                                  precision_distill=True, delta_weight=.3)
        stats = run(3)
        self.assertEqual(stats["precontact_steps"], 6)
        self.assertEqual(stats["prehard_steps"], 6)
        self.assertGreater(stats["fk_pre_xy_error_cm"], 0.)
        self.assertGreater(stats["fk_loss"], 0.)
        self.assertAlmostEqual(stats["loss"], stats["joint_loss"] + stats["odometer_loss"]
                               + .3 * stats["delta_loss"] + stats["fk_loss"], places=5)
        self.assertIsNone(b["teacher"].grad)
        grad = {k: p.grad.clone() for k, p in m.named_parameters() if p.grad is not None}
        split = run(1)
        for k, v in stats.items():
            self.assertAlmostEqual(split[k], v, delta=2e-5)
        for k, g in grad.items():
            torch.testing.assert_close(m.get_parameter(k).grad, g, atol=2e-5, rtol=2e-4)
        b["toy_events"].zero_()
        b["episode_peak_toy_force_n"].zero_()
        clear = run(2)
        self.assertEqual(clear["precontact_steps"], 0)
        self.assertNotIn("fk_pre_xy_error_cm", clear)
