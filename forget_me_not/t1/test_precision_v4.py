"""End-to-end V4 configuration, packed replay, reset and deployment contracts."""
from contextlib import redirect_stdout
from importlib.util import find_spec
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import precision_export, precision_play, precision_probe, precision_terrain, runner, spatial_tof, train
from .curriculum import EpisodeTracker
from .packed import packed_replay
from .policy import T1Policy
from .test_precision_integration import _solver
from .test_spatial_tof import _scene


def configuration(*flags, saved=None):
    args = runner.parser(True).parse_args(["--device", "cpu", "--precision-walk-v4", *flags])
    _, _, cfg, course = runner.configure(args, saved or {}, True)
    return args, cfg, course


class PrecisionV4(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_new_objective_and_migration_boundary(self):
        with patch.object(runner, "resolve_device", return_value=torch.device("cuda:0")):
            args, cfg, course = configuration("--device", "cuda")
            self.assertEqual(args.cuda_budget_gib, 20.)
            self.assertTrue(args.spatial_toys and args.rollout_kv)
            self.assertTrue(cfg["walk_reward_v4"] and cfg["walk_reward_v3"])
            self.assertFalse(cfg["walk_reward_v2"])
            self.assertEqual((course.level, course.window), (0, 2048))
            with self.assertRaisesRegex(ValueError, "budget"):
                configuration("--device", "cuda", "--cuda-budget-gib", "21")
        old = dict(training=dict(precision_walk=True, toy_objective=precision_terrain.V3_OBJECTIVE))
        with self.assertRaisesRegex(ValueError, "init-from"):
            configuration("--resume", "v3.pt", saved=old)
        old["training"]["spatial_toys"] = True
        with self.assertRaisesRegex(ValueError, "init-from"):
            configuration("--resume", "mismatch.pt", saved=old)
        args = runner.parser(True).parse_args(["--precision-walk-v3", "--resume", "v4.pt"])
        with self.assertRaisesRegex(ValueError, "init-from"):
            runner.configure(args, old, True)

    def test_probe_matches_full_bank_first_frame(self):
        for profile in ("small", "paper"):
            model = T1Policy(profile, "waypoint", "tof_v25")
            model.enable_spatial_toys()
            a = model.actor
            x = torch.randn(2, a.memory_encoder[0].in_features, requires_grad=True)
            fast = precision_probe.empty_readout(a, x)
            state = model.initial(len(x))[:, :a.state_dim-a.odometer_side_state_dim]
            state[:, a.cache_state_dim + a.memory_dim] = a.frame_stride
            a._pose_step = x.new_zeros(len(x), 3)
            _, updated, _ = a._backbone_step(a.memory_encoder(x), state[None],
                                             sequence_grad=True, return_choice=True)
            full = updated[0, :, a.cache_state_dim:a.cache_state_dim+a.memory_dim]
            torch.testing.assert_close(fast, full, rtol=1.e-4, atol=1.e-5)
            torch.testing.assert_close(torch.autograd.grad(fast.sum(), x)[0],
                                       torch.autograd.grad(full.sum(), x)[0], rtol=1.e-4, atol=1.e-5)

    def test_cached_measurements_gradients_and_no_labels(self):
        torch.manual_seed(44)
        model = T1Policy("small", "waypoint", "tof_v25")
        model.enable_fmn_toys(precision_walk=True, walk_reward_v3=True)
        model.enable_spatial_toys()
        cfg = dict(terrain="toys", camera="tof_v25", stable=True, difficulty=.4, command_mode="waypoint")
        stream = train.Stream.start(model, 4, cfg, 42)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 2
        stream.obs["depth"][:] = _scene(7.5, 0., box=(.85, .12, .05))
        state, batch = train.collect(model, stream, 12, compact=True)
        frames = batch["relief_frames"]
        self.assertGreater(len(frames), 3)
        self.assertGreater(frames[0].max(), 0.)
        torch.testing.assert_close(frames, spatial_tof.relief_grid(batch["depth_frames"]) / .04)
        with patch.object(spatial_tof, "relief_grid", side_effect=AssertionError("uncached PPO")):
            out = packed_replay(model, state, batch)
        expectation = out["mean"].detach()
        out["mean"].square().sum().backward()
        for encoder in (model.actor.memory_encoder, model.actor.residual_encoder):
            self.assertGreater(encoder[0].weight.grad[:, -27:].abs().sum(), 0.)
        with torch.no_grad():
            del batch["relief_frames"]
            for key in ("height", "pose", "velocity"):
                batch[key].fill_(torch.nan)
            batch["clearance"] = torch.full((12, 4, 196), torch.nan)
            torch.testing.assert_close(expectation, packed_replay(model, state, batch)["mean"])
            logp = train._distribution(model, expectation).log_prob(batch["raw"]).sum(-1)
            torch.testing.assert_close(logp, batch["old_logp"], rtol=1.e-5, atol=1.e-5)

    @unittest.skipUnless(find_spec("warp"), "requires Warp CPU")
    def test_partial_reset_and_return_waypoint_use_fix_and_mission_coordinates(self):
        _, cfg, course = configuration("--fresh", "--start-level", "2", "--num-envs", "4")
        tracker = EpisodeTracker(4, cfg, course)
        with _solver() as lab:
            env = lab(4, cfg, 42, torch.device("cpu"), graph=False)
            self.addCleanup(env.close)
            env.reset()
            origin = env.state["leg_origin"].clone()
            self.assertFalse(torch.equal(origin, env.physics.qpos[:, :2]))
            torch.testing.assert_close(origin, env.task.uwb._xy)
            env.state["goal"][0] = env.physics.qpos[0, :2] + torch.tensor([.05, 0.])
            previous_goal = env.state["goal"][0].clone()
            env.state["remaining"][1] = .001
            env.state["practice_leg"][0] = True
            _, metrics, done, _, _ = env.step_torch(torch.zeros(4, 12), tracker)
            self.assertEqual(done.tolist(), [False, True, False, False])
            self.assertTrue(metrics["practice_segments"][0])
            self.assertFalse(env.state["practice_leg"][0])
            torch.testing.assert_close(env.state["leg_origin"][0], previous_goal)
            env.reset_done(done, cfg)
            torch.testing.assert_close(env.state["leg_origin"][1], env.task.uwb._xy[1])
            torch.testing.assert_close(env.state["leg_origin"][2:], origin[2:])
            torch.testing.assert_close(env.state["leg_origin"][0], previous_goal)

    @unittest.skipUnless(find_spec("warp"), "requires Warp CPU")
    def test_ppo_migration_resume_export_and_play(self):
        with TemporaryDirectory() as tmp, _solver(), redirect_stdout(StringIO()):
            folder = Path(tmp)
            old, new = folder / "old", folder / "new"
            common = ["server", "--device", "cpu", "--num-envs", "4", "--steps", "10",
                      "--profile", "small", "--epochs", "1", "--minibatches", "2",
                      "--iterations", "1", "--no-tensorboard", "--threads", "1"]
            runner.main([*common, "--precision-walk-v3", "--fresh", "--out", str(old)])
            flags = [*common, "--precision-walk-v4", "--out", str(new)]
            runner.main([*flags, "--init-from", str(old / "latest.pt")])
            runner.main(flags)
            path = new / "latest.pt"
            ckpt = torch.load(path, weights_only=True, map_location="cpu")
            self.assertEqual(ckpt["training"]["toy_objective"], precision_terrain.V4_OBJECTIVE)
            self.assertEqual(len(ckpt["optimizer"]["param_groups"]), 4)
            self.assertEqual(ckpt["iteration"], 2)
            for row in map(json.loads, (new / "metrics.jsonl").read_text().splitlines()):
                self.assertEqual((row["level"], row["ppo_steps"], row["numeric_reset"]), (0, 2, 0))
                self.assertAlmostEqual(row["aux_head_lr"], train.SPATIAL_HEAD_LR)
                self.assertLess(row["first_minibatch_kl"], 1.e-4)
                for key in ("toy_rush_cost", "toy_shuffle_cost", "toy_adjustment", "practice_segments",
                            "return_segments", "tof_relief_active_rate", "loss"):
                    self.assertTrue(np.isfinite(row[key]))
            actor, dest = folder / "actor.pt", folder / "play.npz"
            precision_export.export(path, actor)
            deployed = torch.load(actor, weights_only=True, map_location="cpu")
            self.assertTrue(deployed["env"]["walk_reward_v4"])
            self.assertFalse(any(k.startswith(("critic.", "toy_")) for k in deployed["model"]))
            precision_play.main([str(actor), "--data", str(dest), "--level", "4",
                                 "--directions", "0", "--distance", ".2"])
            with np.load(dest, allow_pickle=False) as data:
                relief = spatial_tof.relief_grid(torch.from_numpy(data["depth_m"]))
                np.testing.assert_allclose(data["front_relief_m"], relief.numpy().reshape(-1, 3, 9), atol=1.e-6)
                self.assertEqual(data["waypoint"].shape[1], 5)
                self.assertTrue(np.isfinite(data["target_rad"]).all())
                self.assertTrue((data["time_s"] >= data["uwb_time_s"]).all())
