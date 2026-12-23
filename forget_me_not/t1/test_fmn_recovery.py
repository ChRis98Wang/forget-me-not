"""Keep old five-command checkpoints usable when opting into the V3 speed preset."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from . import runner, train


def old():
    return dict(iteration=4529, profile="paper",
                env=dict(terrain="toys", stable=True, camera="tof_v25", command_mode="waypoint",
                         toy_corridor=True, adaptive_speed=True, dr_preset="deploy", vision_dr="v25"),
                curriculum=dict(level=4, challenge="toys", stable=True, toy_warmup=True),
                training=dict(fmn_toys=True, steps=128, num_envs=512, epochs=4, minibatches=2,
                              lr=3.e-5, target_kl=.015, engine="mjx-warp", batch_envs=32))


def resume(saved, *argv):
    args = runner.parser(True).parse_args(["--resume", "latest.pt", "--fmn-toys", *argv])
    with patch.object(runner, "resolve_device", return_value="cuda:0"):
        start, _, env, course = runner.configure(args, saved, True)
    assert start == saved["iteration"]
    return args, env, course


class RecoveryTests(unittest.TestCase):
    def test_old_v3_and_budget(self):
        saved = old()
        plain, original, _ = resume(saved)
        self.assertNotIn("waypoint_forward_cap", original)
        self.assertFalse(plain.adaptive_actor_lr or plain.rollout_kv)
        a, env, course = resume(saved, "--forward-cap", "1", "--cuda-budget-gib", "20",
                                "--level-floor", "4", "--route-guard", "--adaptive-actor-lr")
        self.assertEqual((a.steps, a.num_envs, a.minibatches, a.epochs), (128, 512, 2, 4))
        self.assertEqual((a.batch_envs, a.auto_batch_envs, a.rollout_kv), (32, True, True))
        self.assertAlmostEqual(a.actor_lr, 3.e-6)
        self.assertEqual(env["waypoint_forward_cap"], 1.)
        self.assertTrue(env["route_guard"])
        for _ in range(6):
            course.record(course.window, 0)
        self.assertEqual((course.level, course.min_level), (4, 4))
        saved.update(env=env, curriculum=course.state())
        saved["training"].update(adaptive_actor_lr=True, actor_lr=1.7e-6, cuda_budget_gib=20,
                                  auto_batch_envs=True, batch_tuned=True, batch_envs=128, rollout_kv=False)
        b, actual, course = resume(saved)
        self.assertEqual(actual, env)
        self.assertEqual((b.actor_lr, b.batch_envs, b.rollout_kv, b.level_floor), (1.7e-6, 128, False, 4))
        self.assertEqual(resume(saved, "--no-adaptive-actor-lr")[0].actor_lr, b.lr)

    def test_preserve_server_floor_and_manual_lr(self):
        for where in ("training", "curriculum", "env"):
            saved = old()
            saved[where]["level_floor"] = 4
            saved["training"]["actor_lr"] = 5.e-6
            a, env, course = resume(saved)
            self.assertEqual((course.min_level, a.actor_lr), (4, 5.e-6))
            self.assertNotIn("level_floor", env)
            self.assertEqual(resume(saved, "--lr", "2.e-5")[0].actor_lr, 2.e-5)

    def test_invalid_and_cross_engine(self):
        for flags in (("--forward-cap", "1.1"), ("--level-floor", "5"),
                      ("--adaptive-actor-lr", "--target-kl", "0"),
                      ("--cuda-budget-gib", "1"), ("--rollout-kv",),
                      ("--engine", "isaaclab"), ("--timing-every", "-1")):
            with self.subTest(flags=flags), self.assertRaises(ValueError):
                resume(old(), *flags)
        args = runner.parser(True).parse_args(["--init-from", "old.pt", "--fmn-toys",
                                              "--engine", "isaaclab", "--device", "cpu"])
        start, _, env, course = runner.configure(args, old(), True)
        self.assertEqual((start, args.steps, course.level, env["waypoint_forward_cap"]), (0, 64, 4, 1.))

    def test_lr_controller(self):
        opt = SimpleNamespace(param_groups=[dict(lr=3.e-5) for _ in range(3)])
        stats = dict(ppo_steps=1, kl_stop=1, approx_kl=.06567, last_minibatch_kl=.184478)

        def adjust():
            return train.adapt_actor_lr(opt, stats, .015, 3.e-5)

        self.assertAlmostEqual(adjust(), 3.e-5 * .35)
        for _ in range(30):
            adjust()
        self.assertAlmostEqual(adjust(), 3.e-7, places=12)
        stats.update(kl_stop=0, ppo_steps=8, approx_kl=.002, last_minibatch_kl=.003)
        self.assertAlmostEqual(adjust(), 3.e-7 * 1.05, places=12)
        stats.update(kl_stop=1, ppo_steps=0, last_minibatch_kl=.11)
        self.assertAlmostEqual(adjust(), 3.e-7 * 1.05, places=12)
        self.assertEqual([g["lr"] for g in opt.param_groups[1:]], [3.e-5, 3.e-5])
