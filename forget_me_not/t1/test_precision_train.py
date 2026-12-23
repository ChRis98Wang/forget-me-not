"""Check v1 resume compatibility, optimized Lab returns and PPO step guards."""
from importlib.util import find_spec
import unittest
from unittest.mock import patch

import torch

from . import precision_terrain, runner, train


class PrecisionTrainingTests(unittest.TestCase):
    def test_versioned_reward_resume_and_transfer(self):
        def config(*extra, ckpt=None):
            args = runner.parser(True).parse_args(["--precision-walk", *extra])
            with patch.object(runner, "resolve_device", return_value="cuda:0"):
                _, _, cfg, course = runner.configure(args, ckpt or {}, True)
            return args, cfg, course

        args, cfg, course = config("--fresh")
        self.assertEqual((args.cuda_budget_gib, args.num_envs, args.steps, args.epochs,
                          args.minibatches, args.batch_envs), (20., 512, 64, 4, 2, 64))
        self.assertTrue(cfg["walk_reward_v2"] and args.rollout_kv and args.auto_batch_envs)
        self.assertFalse(config("--no-walk-reward-v2")[1]["walk_reward_v2"])
        saved = dict(profile="paper", iteration=12, env=dict(cfg), curriculum=course.state(),
                     training=dict(fmn_toys=True, precision_walk=True, engine="isaaclab",
                                   cuda_budget_gib=20., lab_tof="enhanced", num_envs=512,
                                   toy_objective=precision_terrain.OBJECTIVE))
        resume = ("--resume", "latest.pt")
        self.assertTrue(config(*resume, ckpt=saved)[1]["walk_reward_v2"])
        saved["training"]["toy_objective"] = precision_terrain.LEGACY_OBJECTIVE
        with self.assertRaisesRegex(ValueError, "rewards"):
            config(*resume, ckpt=saved)
        del saved["env"]["walk_reward_v2"]
        self.assertFalse(config(*resume, ckpt=saved)[1]["walk_reward_v2"])
        with self.assertRaisesRegex(ValueError, "--init-from"):
            config(*resume, "--walk-reward-v2", ckpt=saved)
        self.assertTrue(config("--init-from", "v1.pt", ckpt=saved)[1]["walk_reward_v2"])
        saved["training"]["toy_objective"] = "foreign"
        with self.assertRaisesRegex(ValueError, "Unknown"):
            config(*resume, ckpt=saved)

    @unittest.skipUnless(find_spec("warp"), "optional Warp runtime missing")
    def test_fused_returns_across_resets(self):
        from .lab_gae import lab_advantages
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            rng = torch.Generator(device=device).manual_seed(64)
            for shape in ((1, 3), (64, 512), (73, 7)):
                tensors = [torch.randn(shape, generator=rng, device=device) for _ in range(3)]
                done = torch.rand(shape, generator=rng, device=device) < .15
                done[:, 0], done[:, 1] = True, False
                expected = train.advantages(*tensors, done, lam=.7)
                actual = lab_advantages(*tensors, done)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                with self.assertRaisesRegex(ValueError, "shape"):
                    lab_advantages(*tensors, done[:, :2])

    @unittest.skipUnless(hasattr(torch.nn.utils, "clip_grads_with_norm_"), "requires separate gradient norms")
    def test_clip_groups_and_reject_before_adam(self):
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            pairs = []
            groups = []
            for scale in (.12, 1., 17.):
                params = [torch.nn.Parameter(torch.zeros(5, device=device)) for _ in range(2)]
                refs = [torch.nn.Parameter(torch.zeros_like(p)) for p in params]
                for p, ref in zip(params, refs):
                    p.grad = torch.arange(5., device=device) * scale
                    ref.grad = p.grad.clone()
                    pairs.append((p, ref, p.grad.clone()))
                torch.nn.utils.clip_grad_norm_(refs, 3., error_if_nonfinite=True)
                groups.append(dict(params=params))
            groups.append(dict(params=[torch.nn.Parameter(torch.ones(1, device=device))]))
            kl = torch.tensor(.018, device=device)
            self.assertFalse(train._clip_if_accepted(groups, kl, .015, 3.))
            for p, _, saved in pairs:
                torch.testing.assert_close(p.grad, saved, rtol=0., atol=0.)
            self.assertTrue(train._clip_if_accepted(groups, kl, .02, 3.))
            for p, ref, _ in pairs:
                torch.testing.assert_close(p.grad, ref.grad, rtol=0., atol=0.)
            pairs[-1][0].grad[0] = float("nan")
            with self.assertRaisesRegex(RuntimeError, "Non-finite"):
                train._clip_if_accepted(groups, kl, .02, 3.)
