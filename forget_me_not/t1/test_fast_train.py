"""Regression checks for complete-sequence microbatch selection and recovery."""
import unittest
from unittest.mock import patch

import torch

from . import runner, train
from .policy import T1Policy


class FastTrainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_launch_and_resume_width(self):
        def resolve(*argv, saved=None):
            args = runner.parser(True).parse_args(["--device", "cpu", "--fmn-toys", "--num-envs",
                                                   "512", "--steps", "128", "--minibatches", "2", *argv])
            runner.configure(args, saved or {}, True)
            return (args.batch_envs, args.auto_batch_envs, args.batch_tuned)

        self.assertEqual(resolve("--batch-envs", "auto"), (32, True, False))
        with patch.object(runner, "resolve_device", return_value="cuda:0"):
            self.assertEqual(resolve(), (32, True, False))
        self.assertEqual(resolve("--batch-envs", "auto", "--steps", "512"), (8, True, False))
        self.assertEqual(resolve("--batch-envs", "auto", "--num-envs", "4"), (2, True, False))
        saved = dict(iteration=20, profile="paper", curriculum=dict(challenge="toys", stable=True),
                     env=dict(terrain="toys", command_mode="waypoint", stable=True, camera="tof_v25"),
                     training=dict(fmn_toys=True, batch_envs=8))
        resume = ["--resume", "latest.pt"]
        self.assertEqual(resolve(*resume, saved=saved), (8, False, False))
        self.assertEqual(resolve(*resume, "--batch-envs", "auto", saved=saved), (32, True, False))
        saved["training"].update(auto_batch_envs=True, batch_limit=16, batch_tuned=False)
        self.assertEqual(resolve(*resume, saved=saved), (16, True, False))
        saved["training"]["batch_tuned"] = True
        self.assertEqual(resolve(*resume, saved=saved), (8, True, True))
        self.assertEqual(resolve(*resume, "--batch-envs", "12", saved=saved), (12, False, False))
        args = runner.parser(True).parse_args(["--device", "cpu", "--batch-envs", "auto"])
        with self.assertRaisesRegex(ValueError, "requires --fmn-toys"):
            runner.configure(args, {}, True)

    def test_timing_selection_and_retry(self):
        tuner = runner._BatchTuner(32)
        for width, seconds in ((32, 8.), (16, 7.), (8, 14.)):
            self.assertEqual(tuner.width, width)
            for elapsed in [100., seconds, 87., seconds]:
                tuner.observe(dict(batch_retries=0, kl_stop=1, update_s=.01))
                tuner.observe(dict(batch_retries=0, kl_stop=0, update_s=elapsed))
        self.assertTrue(tuner.finished)
        self.assertEqual(tuner.width, 16)
        self.assertEqual(tuner.medians, {32: 8., 16: 7., 8: 14.})
        self.assertEqual(tuner.observe(dict(batch_retries=1, batch_envs_used=8, update_s=200.)), 8)
        self.assertEqual(tuner.limit, 8)
        self.assertFalse(tuner.medians)

    def test_retry_after_partial_gradient_is_one_update(self):
        torch.manual_seed(184)
        model = T1Policy("small", "waypoint", "tof_v25")
        model.enable_fmn_toys()
        cfg = dict(terrain="toys", camera="tof_v25", stable=True, command_mode="waypoint")
        stream = train.Stream.start(model, 10, cfg, 871)
        self.addCleanup(stream.envs.close)
        stream.envs[2].max_steps = 5
        train.collect(model, stream, 8, compact=True)
        before = stream.state.clone()
        initial, batch = train.collect(model, stream, 11, compact=True)
        torch.testing.assert_close(before, initial, rtol=0, atol=0)
        self.assertNotEqual(initial.data_ptr(), stream.state.data_ptr())
        logp = train._distribution(model, train.packed_replay(model, initial, batch)["mean"])
        torch.testing.assert_close(logp.log_prob(batch["raw"]).sum(-1), batch["old_logp"],
                                   atol=2.e-5, rtol=1.e-5)
        params = {name: p.clone() for name, p in model.state_dict().items()}

        def run(width, auto):
            torch.manual_seed(441)
            model.load_state_dict(params)
            opt = train.make_optimizer(model, 1.e-5)
            metrics = train.update(model, opt, initial, batch, 2, width, packed=True,
                                   minibatches=2, target_kl=.5, auto_batch_envs=auto)
            self.assertEqual(opt.state[model.log_std]["step"].item(), 4)
            return metrics, {name: p.clone() for name, p in model.state_dict().items()}

        expected, ref = run(2, False)
        original, seen = train._loss, []

        def fail_second(model, state, data, **kwargs):
            self.assertNotIn("reward", data)
            self.assertNotIn("toy_peak_n", data)
            seen.append(len(state))
            loss, metrics = original(model, state, data, **kwargs)
            if len(seen) == 2:
                raise torch.cuda.OutOfMemoryError("simulated OOM after accumulating four trajectories")
            return loss, metrics

        with patch.object(train, "_loss", side_effect=fail_second):
            actual, out = run(4, True)
        self.assertEqual(seen, [4, 1] + [2, 2, 1] * 4)
        self.assertEqual(actual["batch_retries"], 1)
        self.assertEqual(actual["ppo_microbatches"], 12)
        self.assertEqual(actual["batch_envs_used"], 2)
        for key in expected.keys() - {"batch_retries"}:
            self.assertEqual(actual[key], expected[key], key)
        for key in ref:
            torch.testing.assert_close(out[key], ref[key], atol=0., rtol=0., msg=key)
        with patch.object(train, "_loss", side_effect=torch.cuda.OutOfMemoryError):
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                run(4, False)
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                run(1, True)
        with patch.object(train, "_loss", side_effect=RuntimeError("bad state")):
            with self.assertRaisesRegex(RuntimeError, "bad state"):
                run(4, True)

    def test_kl_guard_and_optimizer_errors_are_not_retried(self):
        torch.manual_seed(53)
        model = T1Policy("small", "waypoint", "tof_v25")
        model.enable_fmn_toys()
        cfg = dict(terrain="toys", camera="tof_v25", stable=True, command_mode="waypoint")
        stream = train.Stream.start(model, 3, cfg, 32)
        self.addCleanup(stream.envs.close)
        initial, batch = train.collect(model, stream, 7, compact=True)
        opt = train.make_optimizer(model, 1.e-5)
        batch["old_logp"].add_(1.)
        stats = train.update(model, opt, initial, batch, 4, 2, packed=True,
                             target_kl=.015, auto_batch_envs=True)
        self.assertEqual(stats["ppo_steps"], 0)
        self.assertEqual(stats["kl_stop"], 1)
        self.assertEqual(stats["ppo_microbatches"], 2)
        self.assertGreater(stats["last_minibatch_kl"], .015)
        self.assertFalse(opt.state)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        with patch.object(opt, "step", side_effect=torch.cuda.OutOfMemoryError) as step:
            with self.assertRaises(torch.cuda.OutOfMemoryError):
                train.update(model, opt, initial, batch, 4, 2, packed=True, auto_batch_envs=True)
            step.assert_called_once()
