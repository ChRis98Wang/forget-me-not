"""Optimizer isolation for the optional T1 spatial supervision heads."""
from copy import deepcopy
import unittest

import torch
from torch import nn

from . import train


def example():
    model = nn.Module()
    model.actor = nn.Module()
    model.actor.vision = nn.Linear(2, 2)
    model.actor.odo_head = nn.Linear(2, 1)
    model.critic = nn.Linear(2, 1)
    model.toy_occ = nn.Linear(2, 2)
    model.toy_clearance = nn.Linear(2, 2)
    return model


class SpatialOptimizer(unittest.TestCase):
    def test_legacy_layout_and_kl_adaptation(self):
        model = example()
        base = 2.e-5
        names = {id(p): name for name, p in model.named_parameters()}

        def layout(opt):
            return [[names[id(p)] for p in g["params"]] for g in opt.param_groups]

        old = layout(train.make_optimizer(model, base))
        self.assertEqual(len(old), 3)
        model.spatial_toys = False
        self.assertEqual(layout(train.make_optimizer(model, base)), old)
        model.spatial_toys = True
        opt = train.make_optimizer(model, base)
        actor, critic, odo, heads = layout(opt)
        self.assertEqual(actor + heads, old[0])
        self.assertEqual([critic, odo], old[1:])
        self.assertEqual(heads, ["toy_occ.weight", "toy_occ.bias", "toy_clearance.weight", "toy_clearance.bias"])
        opt.param_groups[0]["lr"] = base / 10
        metrics = dict(ppo_steps=1, kl_stop=1, approx_kl=.02, last_minibatch_kl=.03)
        rate = train.adapt_actor_lr(opt, metrics, .015, base)
        self.assertLess(rate, base / 10)
        self.assertEqual([g["lr"] for g in opt.param_groups], [rate, base, base, train.SPATIAL_HEAD_LR])

    @unittest.skipUnless(hasattr(torch.nn.utils, "clip_grads_with_norm_"), "requires separate gradient norms")
    def test_head_clipping_kl_rejection_and_resume(self):
        model = example()
        model.spatial_toys = True
        opt = train.make_optimizer(model, 2.e-5)
        opt.param_groups[0]["lr"] = 2.e-6
        actor = model.actor.vision.weight
        actor.grad = torch.ones_like(actor)
        heads = opt.param_groups[-1]["params"]
        for p in heads:
            p.grad = torch.full_like(p, 100.)
        self.assertFalse(train._clip_if_accepted(opt.param_groups, torch.tensor(.02), .015, 3.))
        self.assertTrue(all((p.grad == 100.).all() for p in heads))
        self.assertTrue(train._clip_if_accepted(opt.param_groups, torch.tensor(.01), .015, 3.))
        torch.testing.assert_close(actor.grad, torch.ones_like(actor))
        self.assertAlmostEqual(torch.cat([p.grad.flatten() for p in heads]).norm().item(), 3., places=5)
        opt.step()
        copy = deepcopy(model)
        resumed = train.make_optimizer(copy, 2.e-5)
        resumed.load_state_dict(deepcopy(opt.state_dict()))
        for m, o in ((model, opt), (copy, resumed)):
            o.zero_grad(set_to_none=True)
            for p in m.parameters():
                p.grad = torch.full_like(p, -.5)
            o.step()
        for a, b in zip(model.parameters(), copy.parameters()):
            torch.testing.assert_close(a, b, rtol=0., atol=0.)
