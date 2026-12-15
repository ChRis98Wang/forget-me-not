"""Compare the accelerated learner against the original online actor unroll."""
import unittest

import torch

from . import runner, train
from .policy import T1Policy
from .packed import packed_replay


class PackedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(372)

    def test_full_memory_overwrites_and_resets(self):
        for profile in ("small", "paper"):
            with self.subTest(profile=profile):
                m = T1Policy(profile)
                a = m.actor
                state = m.initial(3)
                # Exercise the learned age/pose contributions, zero at initialization.
                with torch.no_grad():
                    for param in (a.age_rel_map, a.age_offset, a.pose_proj, a.pose_read, a.pose_bias):
                        param.normal_(0, .025)
                    a.odo_gru_candidate_bias.normal_()
                    a.odo_head.weight.mul_(10)
                    cache, flags, readout, _ = a._unpack(state[None])
                    cache.normal_(0, .1)
                    flags.fill_(1.)
                    readout.normal_()
                    _, n, tau, _ = a._split_selection(state)
                    n.fill_(210)
                    tau.copy_(torch.arange(11, 211))
                    a._split_pose(state).normal_(0, .25)
                    state[:, a.state_dim - a.odometer_side_state_dim:].normal_(0, .1)
                    state[:, a.state_dim - 1] = 1.
                steps = 13
                b = dict(proprio=torch.randn(steps, 3, 44), command=torch.randn(steps, 3, 3),
                         depth=torch.rand(steps, 3, 42, 72, requires_grad=True),
                         fresh=torch.zeros(steps, 3, dtype=torch.bool),
                         done=torch.zeros(steps, 3, dtype=torch.bool),
                         choice=torch.zeros(steps, 3, a.long_term_length, dtype=torch.bool))
                # The first robot promotes and discards entries, overwriting
                # one slot twice. The second resets twice. The third never sees a frame.
                b["fresh"][[0, 3, 6, 9, 12], 0] = True
                b["choice"][[0, 6], 0, 13] = True
                b["choice"][9, 0, 7] = True
                b["fresh"][[1, 4, 5, 10], 1] = True
                b["done"][[3, 4], 1] = True
                b["choice"][1, 1, 9] = True
                params = dict(m.actor.named_parameters(), depth=b["depth"])

                def results(fn):
                    out = fn(m, state, b)
                    loss = sum(v.square().mean() for k, v in out.items() if k != "choice")
                    grads = torch.autograd.grad(loss, tuple(params.values()), allow_unused=True)
                    return {k: v.detach() for k, v in out.items()}, dict(zip(params, grads))

                ref, grads = results(train.replay)
                fast, actual = results(packed_replay)
                for k in ref:
                    torch.testing.assert_close(fast[k], ref[k], atol=5.e-6, rtol=1.e-4, msg=k)
                for name in params:
                    torch.testing.assert_close(actual[name], grads[name], atol=2.e-5, rtol=2.e-4, msg=name)
                self.assertFalse(actual["depth"][~b["fresh"]].any())
                self.assertTrue(actual["depth"][b["fresh"]].any())
                self.assertFalse(fast["step"][1:][b["done"][:-1]].any())

    @torch.no_grad()
    def test_no_future_frames_or_cross_episode_features(self):
        model = T1Policy()
        stream = train.Stream.start(model, 2, dict(terrain="flat"), 3)
        self.addCleanup(stream.envs.close)
        stream.envs[0].max_steps = 8
        train.collect(model, stream, 2)
        state, b = train.collect(model, stream, 16)
        ref = packed_replay(model, state, b)
        depth = b["depth"].clone()
        depth[:6, 0].zero_()   # Reset before tick 6.
        depth[8:, 1].zero_()   # Future frame of the other robot.
        other = packed_replay(model, state, dict(b, depth=depth))
        for key in ("mean", "height", "velocity", "stationary"):
            torch.testing.assert_close(other[key][6:, 0], ref[key][6:, 0])
            torch.testing.assert_close(other[key][:8, 1], ref[key][:8, 1])
        no_image = dict(b, fresh=torch.zeros_like(b["fresh"]), choice=torch.zeros_like(b["choice"]))
        held = train.replay(model, state, no_image)
        for k, v in packed_replay(model, state, no_image).items():
            torch.testing.assert_close(v, held[k])

    def test_ppo_and_gradient_accumulation(self):
        model = T1Policy()
        stream = train.Stream.start(model, 3, dict(terrain="stones", camera="tof_main"), 42)
        self.addCleanup(stream.envs.close)
        stream.envs[0].max_steps = 3
        stream.envs[1].max_steps = 8
        train.collect(model, stream, 7)
        initial, b = train.collect(model, stream, 13)
        opt = train.make_optimizer(model, 0.)
        ref = train.update(model, opt, initial, b, 1)
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        fast = train.update(model, opt, initial, b, 1, batch_envs=2, packed=True)
        for k in ref:
            self.assertAlmostEqual(fast[k], ref[k], delta=1.e-4, msg=k)
        for name, p in model.named_parameters():
            if name in grads:
                torch.testing.assert_close(p.grad, grads[name], atol=2.e-5, rtol=2.e-4, msg=name)

    def test_paper_replay_resume_and_override(self):
        def resolve(ckpt, *options):
            args = runner.parser(True).parse_args(["--device", "cpu", "--profile", "paper", *options])
            runner.configure(args, ckpt, True)
            return args.replay, args.batch_envs
        old = dict(training=dict(batch_envs=4), profile="paper", iteration=566)
        self.assertEqual(resolve({}), ("packed", 16))
        self.assertEqual(resolve(old), ("packed", 4))
        self.assertEqual(resolve(old, "--batch-envs", "16"), ("packed", 16))
        self.assertEqual(resolve(old, "--replay", "serial"), ("serial", 4))
        self.assertEqual(resolve(dict(training=dict(batch_envs=8, replay="serial"))), ("serial", 8))

    @torch.no_grad()
    def test_bounded_sampling_keeps_async_rows_aligned(self):
        model = T1Policy()
        stream = train.Stream.start(model, 5, dict(terrain="flat"), 73)
        self.addCleanup(stream.envs.close)
        stream.envs[3].max_steps = 3
        train.collect(model, stream, 6, compact=True)
        self.assertEqual(stream.fresh_ids, [3])
        single = train._sample_action(model, stream.obs, stream.state, stream.fresh_ids)
        chunks = train._sample_action(model, stream.obs, stream.state, stream.fresh_ids, width=2)
        for got, expected in zip(chunks, single):
            torch.testing.assert_close(got, expected, atol=5.e-6, rtol=1.e-4)

    def test_optimizer_steps_and_split_minibatches(self):
        model = T1Policy()
        stream = train.Stream.start(model, 6, dict(terrain="flat"), 91)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 3
        state, batch = train.collect(model, stream, 11, compact=True)
        opt = train.make_optimizer(model, 0.)
        reference = train.update(model, opt, state, batch, 1, packed=True)
        result = train.update(model, opt, state, batch, 2, batch_envs=2, packed=True, minibatches=2)
        self.assertEqual(int(opt.state[model.log_std]["step"]), 5)
        for k in reference:
            self.assertAlmostEqual(result[k], reference[k], delta=1.e-4, msg=k)
        with self.assertRaises(ValueError):
            train.update(model, opt, state, batch, 1, packed=True, minibatches=4)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for GPU replay parity")
    def test_cuda_resets_and_gradients(self):
        model = T1Policy("paper").cuda()
        stream = train.Stream.start(model, 3, dict(terrain="flat"), 14)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 4
        state, batch = train.collect(model, stream, 11)
        opt = train.make_optimizer(model, 0.)
        ref = train.update(model, opt, state, batch, 1)
        grads = {k: p.grad.clone() for k, p in model.named_parameters() if p.grad is not None}
        fast = train.update(model, opt, state, batch, 1, packed=True)
        self.assertAlmostEqual(fast["loss"], ref["loss"], delta=1.e-3)
        for name, p in model.named_parameters():
            if name in grads:
                torch.testing.assert_close(p.grad, grads[name], atol=2.e-4, rtol=2.e-3, msg=name)
