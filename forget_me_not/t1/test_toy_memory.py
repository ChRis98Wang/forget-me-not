"""Sensor alignment, T1 kinematics, rollout and transfer tests."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import mujoco
import numpy as np
import torch

from . import depth, evaluate, gait, runner, train
from .env import T1Env
from .inference import T1Controller
from .policy import T1Policy
from .toy_memory import EVIDENCE, STATE, FRAMES, POINTS, ToyMemory, advance, raster

CFG = dict(camera="tof_v25", terrain="toys", command_mode="waypoint", stable=True,
           difficulty=0., speed=.20, frequency=1.65, duty=.60, approach_m=.50)


def policy(enabled=True, mode="waypoint"):
    return T1Policy("small", mode, "tof_v25", toy_memory=enabled, delayed=False)


class ToyMemoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(112)

    def test_compensation_and_grid_boundaries(self):
        points = torch.tensor([[[.65, .12, .85]]])
        after = advance(points, torch.tensor([[.52, .02, torch.pi/2]]))
        torch.testing.assert_close(after, torch.tensor([[[.10, -.13, .85]]]))
        # A world-fixed point moves backwards under the chassis and comes
        # back on the reverse leg. The same bin is recovered without blur.
        walking = torch.tensor([[.005, 0., 0.]])
        shifted = points
        for _ in range(180):
            shifted = advance(shifted, walking)
        self.assertLess(shifted[0, 0, 0], 0.)
        for _ in range(180):
            shifted = advance(shifted, -walking)
        torch.testing.assert_close(points, shifted)
        outside = torch.tensor([[[-.57, 0., 1.], [1.31, 0., 1.], [0., .56, 1.], [0., -.56, 1.]]])
        self.assertFalse(raster(outside).any())
        self.assertEqual(int(raster(points).argmax()), 13*18+11)

    def test_latency_async_arrivals_and_eviction(self):
        class Sensor(torch.nn.Module):
            def forward(self, image):
                result = image.new_zeros((len(image), 8, 3))
                result[:, 0] = result.new_tensor([.7, .11, .9])
                return result

        m = ToyMemory(5, 64)
        m.depth = Sensor()
        s = torch.zeros(2, STATE)
        step = torch.tensor([[.01, 0., 0.]]*2)
        for _ in range(2):
            s, _ = m.observe(s, step, None, None)
        s, grid = m.observe(s, step, torch.ones(1, 42, 72), torch.tensor([1]))
        torch.testing.assert_close(s[1, :3], torch.tensor([.67, .11, .9]))
        self.assertFalse(grid[0].any())
        self.assertTrue(grid[1].any())
        s, _ = m.observe(s, step, None, None)
        self.assertEqual(int((s[1, 2:FRAMES*POINTS*3:3] > 0).sum()), 1)
        self.assertAlmostEqual(float(s[1, 0]), .66, places=6)
        s[0, (FRAMES-1)*POINTS*3:(FRAMES-1)*POINTS*3+3] = torch.tensor([.11, 0., 1.])
        s, _ = m.observe(s, step, torch.ones(1, 42, 72), torch.tensor([0]))
        self.assertEqual(int((s[0, 2:FRAMES*POINTS*3:3] > 0).sum()), 1)
        self.assertAlmostEqual(float(s[1, 0]), .65, places=6)

    def test_proprio_fk_against_mujoco(self):
        env = T1Env(**CFG)
        env.reset()
        m = ToyMemory(5, 64)
        rng = np.random.default_rng(12)
        for _ in range(12):
            q = gait.HOME + rng.uniform(-.22, .22, 12)
            rot = depth.rotation(np, *rng.uniform(-20, 20, 3))
            env.data.qpos[env._q] = q
            mujoco.mju_mat2Quat(env.data.qpos[3:7], rot.ravel())
            mujoco.mj_forward(env.model, env.data)
            yaw = np.arctan2(rot[1, 0], rot[0, 0])
            lev = depth.rotation(np, 0., 0., np.rad2deg(yaw))
            expected = (env.data.site_xpos[env._sites] - env.data.qpos[:3]) @ lev[:, :2]
            obs = gait.proprio(env.data.qvel[3:6], -rot[2], q, np.zeros(12), np.zeros(12), env.state)
            actual = m.feet(torch.from_numpy(obs)[None])
            np.testing.assert_allclose(actual[0], expected, atol=1.e-6)

    def test_transfer_exact_and_velocity_to_waypoint(self):
        old, model = policy(False), policy()
        model.load_transfer(old.state_dict(), "waypoint")
        stream = train.Stream.start(old, 2, CFG, 2027)
        self.addCleanup(stream.envs.close)
        state = model.initial(2)
        state[:, -STATE:-STATE+3] = torch.tensor([.18, .16, 1.])
        a, orig, _ = train._act(old, stream.obs, old.initial(2))
        b, new, aux = train._act(model, stream.obs, state)
        torch.testing.assert_close(a, b, atol=0., rtol=0.)
        torch.testing.assert_close(orig, new[:, :-STATE], atol=0., rtol=0.)
        self.assertFalse(aux["toy_delta"].any())
        for enabled in (True, False):
            source = policy(enabled, "velocity")
            model.load_transfer(source.state_dict(), "velocity")
            if enabled:
                torch.testing.assert_close(model.toy.correct[0].weight[:, :-5], source.toy.correct[0].weight[:, :-3])
                self.assertFalse(model.toy.correct[0].weight[:, -5:].any())
        broken = old.state_dict()
        del broken["actor.memory_encoder.0.weight"]
        with self.assertRaises(RuntimeError):
            model.load_transfer(broken, "waypoint")

    def test_support_and_gradients_on_replayed_evidence(self):
        model = policy()
        stream = train.Stream.start(model, 3, CFG, 2027)
        self.addCleanup(stream.envs.close)
        # Seed a sensor return by the front left foot, before a partial reset.
        stream.state[0, -STATE:-STATE+3] = torch.tensor([.18, .17, 1.])
        stream.envs[0].max_steps = 4
        with torch.no_grad():
            model.toy.correct[-1].bias.fill_(.2)
        old, batch = train.collect(model, stream, 10)
        self.assertTrue(batch["done"][3, 0])
        self.assertTrue(batch["toy_evidence"][3, 0, :12*18].any())
        self.assertFalse(batch["toy_evidence"][4, 0, :12*18].any())
        serial = train.replay(model, old, batch)
        packed = train.packed_replay(model, old, batch)
        self.assertGreater(serial["toy_delta"][0, 0, 0].item(), 0.)
        self.assertFalse(serial["toy_delta"][0, 0, 3:].any())
        self.assertLessEqual(serial["toy_delta"].abs().max().item(), .45)
        for k in ("mean", "toy_delta", "toy_logits"):
            torch.testing.assert_close(serial[k], packed[k], atol=5.e-6, rtol=1.e-4)
        logp = train._distribution(model, packed["mean"]).log_prob(batch["raw"]).sum(-1)
        torch.testing.assert_close(logp, batch["old_logp"], atol=2.e-5, rtol=2.e-5)
        # Simulation labels must not enter either action path.
        altered = dict(batch, pose=batch["pose"]+1., height=batch["height"]+.1,
                       velocity=batch["velocity"]-1.)
        torch.testing.assert_close(train.packed_replay(model, old, altered)["mean"], packed["mean"])
        def gradients(out):
            loss = out["mean"].sum() + train.occupancy_loss(out, batch)[0]
            return torch.autograd.grad(loss, tuple(model.toy.parameters()), materialize_grads=True)
        for a, b in zip(gradients(serial), gradients(packed)):
            torch.testing.assert_close(a, b, atol=1.e-5, rtol=1.e-4)
        # PPO must actually optimize the head on a compact rollout.
        stream.state[1, -STATE:-STATE+3] = torch.tensor([.18, .17, 1.])
        state, data = train.collect(model, stream, 7, compact=True)
        before = model.toy.correct[-1].weight.detach().clone()
        stats = train.update(model, train.make_optimizer(model, 2.e-5), state, data, 1, packed=True)
        self.assertFalse(torch.equal(before, model.toy.correct[-1].weight))
        self.assertGreater(stats["toy_delta_abs"], 0.)
        self.assertTrue(np.isfinite(list(stats.values())).all())

    @torch.no_grad()
    def test_microbatch_matches_online_and_reset(self):
        model = policy()
        stream = train.Stream.start(model, 5, CFG, 2027)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 3
        model.toy.correct[-1].weight.normal_(0., .05)
        stream.state[:, -STATE:-STATE+3] = torch.tensor([.17, .17, 1.])
        for count in (0, 3, 1):
            if count:
                train.collect(model, stream, count)
            args = (model, stream.obs, stream.state, stream.fresh_ids)
            for a, b in zip(train._sample_action(*args), train._sample_action(*args, width=2)):
                torch.testing.assert_close(a, b, atol=1.e-5, rtol=1.e-4)

    def test_occupancy_does_not_confuse_common_height_shift(self):
        b = dict(height=torch.zeros(2, 3, 81), pose=torch.zeros(2, 3, 4))
        b["pose"][..., 2] = .4
        b["height"][:, :, (0, 80)] = .04
        out = dict(toy_logits=torch.full_like(b["height"], -1.), toy_delta=torch.zeros(2, 3, 12))
        out["toy_logits"][..., (0, 80)] = 1.
        loss, metrics = train.occupancy_loss(out, b)
        self.assertEqual(metrics["near_tp"], metrics["near_true"])
        self.assertEqual(metrics["front_tp"], metrics["front_true"])
        b["pose"][..., 2] -= .05
        b["height"] += .05
        shifted, _ = train.occupancy_loss(out, b)
        torch.testing.assert_close(shifted, loss)

    def test_checkpoint_migration_and_automatic_resume(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            source = Path(root)/"old.pt"
            dst = Path(root)/"new"
            torch.save(dict(profile="small", env=CFG, model=policy(False).state_dict()), source)
            base = ["toys", "--waypoint", "--device", "cpu", "--workers", "0", "--no-tensorboard",
                    "--iterations", "1", "--steps", "6", "--epochs", "1", "--num-envs", "2",
                    "--minibatches", "1", "--out", str(dst)]
            runner.main(base + ["--init-from", str(source), "--toy-memory", "--vision-dr", "v25"])
            with self.assertRaises(SystemExit):
                runner.main(base + ["--no-toy-memory"])
            runner.main(base)
            ckpt = torch.load(dst/"latest.pt", weights_only=True)
            self.assertEqual(ckpt["iteration"], 2)
            self.assertTrue(ckpt["training"]["toy_memory"])
            self.assertAlmostEqual(ckpt["optimizer"]["param_groups"][-1]["lr"], 8.e-5)
            ctrl = T1Controller.from_checkpoint(dst/"latest.pt")
            self.assertTrue(ctrl.policy.toy.delayed)
            with torch.inference_mode():
                ctrl.memory.fill_(1.)
            ctrl.reset()
            self.assertFalse(ctrl.memory.any())
            with self.assertRaises(SystemExit):
                evaluate.main(["--checkpoint", str(source), "--disable-toy-correction"])
            with self.assertRaises(SystemExit):
                runner.main(["server", "--terrain", "flat", "--toy-memory", "--device", "cpu",
                             "--out", str(Path(root)/"flat")])
