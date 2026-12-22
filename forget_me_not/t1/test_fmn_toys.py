"""FMN-only toy training, independent privileged value memory and deployment."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from . import runner, train
from .fmn_value import online_value
from .inference import T1Controller
from .policy import T1Policy


def memory_model():
    model = T1Policy("small", "waypoint", "tof_v25")
    model.enable_fmn_toys()
    return model


class FMNToysTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(2)

    def test_preset_and_invalid_combinations(self):
        def launch(*extra, state=None):
            args = runner.parser(True).parse_args(["--device", "cpu", "--fmn-toys", *extra])
            _, _, env, course = runner.configure(args, state or {}, True)
            return args, env, course
        args, env, course = launch()
        self.assertEqual((args.profile, args.num_envs, args.steps, args.epochs,
                          args.minibatches, args.batch_envs, args.replay), ("paper", 1024, 512, 4, 8, 8, "packed"))
        self.assertEqual((env["command_mode"], env["terrain"], env["camera"], env["vision_dr"],
                          env["dr_preset"], course.level), ("waypoint", "toys", "tof_v25", "v25", "deploy", 4))
        self.assertEqual(env["difficulty"], .4)
        self.assertTrue(course.toy_warmup)
        self.assertEqual(launch("--start-level", "0")[2].level, 0)
        self.assertEqual(launch("--start-level", "4")[2].min_level, -3)
        self.assertEqual(launch("--start-level", "-3")[2].level, -3)
        for extra in (["--command-mode", "velocity"], ["--challenge", "bridge"],
                      ["--direct-velocity"], ["--replay", "serial"], ["--resume", "old.pt"]):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                launch(*extra)
        with self.assertRaisesRegex(ValueError, "external toy cache"):
            launch("--init-from", "cache.pt", state={"training": {"toy_memory": True}})

    def test_value_replay_across_rollouts_resets_and_peek(self):
        model = memory_model()
        c = model.critic
        self.assertIsNot(c, model.actor)
        self.assertEqual(c.odometer_side_state_dim, 0)
        self.assertEqual(c.pose_step_term, "odometer_step_true")
        with torch.no_grad():
            c.pose_proj.normal_(0, .02)
            c.pose_read.normal_(0, .02)
        state = c.initial_state(2)[0]
        # Keep one continuous world and one with an offset camera and reset.
        for roll in range(2):
            n = 217
            b = dict(proprio=torch.randn(n, 2, 44), command=torch.randn(n, 2, 5),
                     height=torch.randn(n, 2, 81)*.04, velocity=torch.randn(n, 2, 3),
                     fresh=torch.zeros(n, 2, dtype=torch.bool), done=torch.zeros(n, 2, dtype=torch.bool),
                     target_step=torch.randn(n, 2, 3)*.01, critic_initial=state.clone()[None])
            b["fresh"][::5, 0] = True
            b["fresh"][2::5, 1] = True
            b["done"][101, 1] = True
            b["target_step"][102, 1] = 0
            values, choices = [], []
            for i in range(n):
                obs = {k: b[k][i] for k in ("proprio", "command", "height", "velocity")}
                ids = b["fresh"][i].nonzero().flatten().tolist()
                if i in (0, 101, 102):
                    old = state.clone()
                    peek, _, _ = online_value(model, obs, state, b["target_step"][i], ids, peek=True)
                    self.assertTrue(torch.equal(state, old))
                value, state, choice = online_value(model, obs, state, b["target_step"][i], ids)
                if i in (0, 101, 102):
                    torch.testing.assert_close(value, peek)
                values.append(value)
                choices.append(choice)
                if b["done"][i].any():
                    state[b["done"][i]] = 0
            b["critic_choice"] = torch.stack(choices)
            self.assertTrue(b["critic_choice"][:, 0].any())
            b["height"].requires_grad_()
            replay = train.packed_value(model, b)
            torch.testing.assert_close(replay, torch.stack(values), atol=7e-6, rtol=1.e-4)
            replay[-1].sum().backward()
            self.assertFalse(b["height"].grad[:102, 1].any())
            self.assertTrue(b["height"].grad[0, 0].any())
            self.assertTrue(c.memory_encoder[0].weight.grad.abs().sum() > 0)
            self.assertTrue(all(p.grad is None for p in model.actor.parameters()))

    def test_occupancy_only_supervises_actor_readout(self):
        model = memory_model()
        cfg = dict(camera="tof_v25", terrain="toys", stable=True, difficulty=0., command_mode="waypoint")
        stream = train.Stream.start(model, 3, cfg, 72)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 7
        s, b = train.collect(model, stream, 18, compact=True)
        self.assertTrue(b["done"][:, 1].any())
        torch.testing.assert_close(train.packed_value(model, b), b["value"], atol=5e-6, rtol=1e-4)
        self.assertFalse(b["bootstrap"][b["done"]].any())
        out = train.packed_replay(model, s, b)
        # Mutating all teacher-only inputs, including the critic bank, cannot
        # change either actions or occupancy logits.
        altered = dict(b)
        for key in ("pose", "velocity", "height", "target_step", "critic_initial"):
            altered[key] = torch.randn_like(b[key])
        alt = train.packed_replay(model, s, altered)
        for key in ("mean", "toy_logits"):
            torch.testing.assert_close(alt[key], out[key], rtol=0, atol=0)
        occ = out["toy_logits"]
        occ.retain_grad()
        loss, _ = train.occupancy_loss(occ, b["height"], b["pose"], b["fresh"])
        loss.backward()
        self.assertFalse(occ.grad[~b["fresh"]].any())
        for module in (model.toy_occ, model.actor.memory_encoder, model.actor.observation_encoders,
                       model.actor.layers, model.actor.down_projection):
            self.assertTrue(any(p.grad is not None and p.grad.any() for p in module.parameters()))
        for module in (model.critic, model.actor.residual_encoder, model.actor.module):
            self.assertTrue(all(p.grad is None for p in module.parameters()))
        self.assertTrue(all(p.grad is None for k, p in model.actor.named_parameters() if k.startswith("odo_")))
        with torch.no_grad():
            model.toy_occ.weight.fill_(5.)
            model.toy_occ.bias.fill_(7.)
            torch.testing.assert_close(train.packed_replay(model, s, b)["mean"], out["mean"], atol=0, rtol=0)
        opt = train.make_optimizer(model, 1.e-5)
        metrics = train.update(model, opt, s, b, 1, 2, packed=True, target_kl=.015)
        for key in ("toy_occ_loss", "toy_occ_near_precision", "toy_occ_front_recall", "ppo_steps"):
            self.assertIn(key, metrics)
        self.assertEqual(metrics["ppo_steps"], 1.)

    def test_legacy_transfer_resume_and_deploy(self):
        with TemporaryDirectory() as d, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            path = Path(d)
            original = T1Policy("small", "waypoint", "tof_v25")
            ckpt = dict(profile="small", model=original.state_dict(), iteration=5350,
                        env=dict(terrain="toys", camera="tof_v25", command_mode="waypoint", stable=True))
            torch.save(ckpt, path/"prior.pt")
            flags = ["server", "--fmn-toys", "--device", "cpu", "--workers", "0", "--iterations", "1",
                     "--out", str(path/"new"), "--no-tensorboard"]
            runner.main([*flags, "--init-from", str(path/"prior.pt"), "--num-envs", "2",
                         "--minibatches", "1", "--steps", "12", "--epochs", "1"])
            saved = path/"new/latest.pt"
            for it in (1, 2):
                if it == 2:
                    runner.main(flags)
                c = torch.load(saved, weights_only=True)
                self.assertTrue(c["training"]["fmn_toys"])
                self.assertEqual(c["training"]["steps"], 12)
                self.assertEqual(c["training"]["toy_objective"], "footprint_v3")
                self.assertEqual(c["curriculum"]["level"], 4)
                self.assertTrue(c["curriculum"]["toy_warmup"])
                self.assertEqual(c["env"]["difficulty"], .4)
                self.assertEqual(c["iteration"], it)
                self.assertEqual(c["total_samples"], it * 24)
                self.assertTrue(json.loads((path/"new"/f"config_{it-1}.json").read_text())["fmn_toys"])
            loaded = T1Controller.from_checkpoint(saved).policy
            self.assertFalse(loaded.fmn_toys)
            self.assertIsNone(loaded.critic)
            self.assertEqual(loaded.initial(1).shape, original.initial(1).shape)
            for k, v in loaded.state_dict().items():
                torch.testing.assert_close(v, c["model"][k], rtol=0, atol=0)
            c["model"].pop("actor.memory_encoder.0.weight")
            with self.assertRaises(RuntimeError):
                original.load_deployment(c)
