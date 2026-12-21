"""Toy-only labels, gradients, and isolation of existing training histories."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import challenges, lab_task, runner, train
from .policy import T1Policy
from .toy_map import toy_heights


class ToyMapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_raster_bounds_rotation_occlusion_and_inactive_slots(self):
        # A small toy falls between the old .12 m probes. A second one
        # overlaps the same cell; two more sit at the front and rear.
        base = np.array([0., 0., .4], np.float32)
        boxes = np.array([[.045, .025, .024, .02, .025], [.04, .03, .024, .02, .06],
                          [1.25, .12, .03, .02, .05], [-.53, -.12, .025, .02, .04],
                          [1.4, 0., .03, .02, .04], [.8, .1, .03, .02, -1.]], np.float32)
        expected = np.zeros((9, 9), np.float32)
        expected[3, 4], expected[8, 5], expected[0, 3] = .06, .05, .04
        np.testing.assert_allclose(toy_heights(np, base, 0., boxes), expected.ravel())
        turned = boxes.copy()
        turned[:, :4] = boxes[:, [1, 0, 3, 2]]
        turned[:, 0] *= -1
        args = (np.stack((base, base)), np.array([0., np.pi/2], np.float32), np.stack((boxes, turned)))
        heights = toy_heights(lab_task._TorchOps("cpu"), *map(torch.from_numpy, args))
        np.testing.assert_allclose(heights.numpy(), np.tile(expected.ravel(), (2, 1)))

    def test_relief_and_precision_ignore_repeated_frames(self):
        pose = torch.zeros(3, 2, 4)
        pose[..., 2] = .37
        target = (.4-pose[..., 2:3]).expand(-1, -1, 81).clone()
        target[0, 0, 2] += .025
        target[2, 1] += .06  # Fully covered frame.
        pred = target.clone()
        pred[1] += 1.  # Stale.
        fresh = torch.tensor([[True, True], [False, False], [True, True]])
        loss, m = train.toy_map_loss(pred, target, pose, fresh)
        self.assertEqual(loss.item(), 0.)
        self.assertTrue(m["map_tp"] == m["map_found"] == m["map_true"])
        self.assertAlmostEqual(float(m["map_true"]), 82/(3*2*81))
        pred[0, 0, 2] -= .025
        pred.requires_grad_()
        loss, _ = train.toy_map_loss(pred, target, pose, fresh)
        self.assertGreater(loss.item(), 0.)
        shifted, _ = train.toy_map_loss(pred+.05, target, pose, fresh)
        torch.testing.assert_close(shifted, loss)
        loss.backward()
        self.assertLess(pred.grad[0, 0, 2].item(), 0.)
        self.assertGreater(pred.grad[0, 0, 3].item(), 0.)
        self.assertFalse(pred.grad[1].any())
        empty, _ = train.toy_map_loss(pred, target, pose, torch.zeros_like(fresh))
        self.assertEqual(empty.item(), 0.)

    def test_visual_gradients_and_packed_replay(self):
        torch.manual_seed(314)
        model = T1Policy(command_mode="waypoint")
        cfg = dict(terrain="toys", difficulty=0., stable=True, command_mode="waypoint")
        stream = train.Stream.start(model, 3, cfg, 17)
        self.addCleanup(stream.envs.close)
        state, b = train.collect(model, stream, 12)
        b["height"][0, :, 0] += .04
        params = dict(model.named_parameters())
        def gradients(replay):
            out = replay(model, state, b)
            loss, _ = train.toy_map_loss(out["height"], b["height"], b["pose"], b["fresh"])
            # Serial state concatenation gives zero for detached slots, while
            # packed replay omits them entirely. Compare numerical gradients.
            grad = torch.autograd.grad(loss, tuple(params.values()), materialize_grads=True)
            return out["mean"].detach(), dict(zip(params, grad))

        ref, grads = gradients(train.replay)
        packed, fast = gradients(train.packed_replay)
        torch.testing.assert_close(packed, ref, atol=5.e-6, rtol=1.e-4)
        for name, g in grads.items():
            torch.testing.assert_close(g, fast[name], atol=2.e-5, rtol=2.e-4, msg=name)
            if name.startswith(("actor.odo_", "critic.", "actor.module.")):
                self.assertFalse(g.any(), name)
        for prefix in ("actor.observation_encoders.", "actor.memory_encoder.", "actor.aux_terrain_decoder."):
            self.assertTrue(any(g.abs().sum() > 0
                                for name, g in grads.items() if name.startswith(prefix)), prefix)
        # Privileged label changes must never reach the sampled action.
        modified = dict(b, height=b["height"] + 1., pose=b["pose"] - 1.)
        torch.testing.assert_close(train.packed_replay(model, state, modified)["mean"], ref,
                                   atol=5.e-6, rtol=1.e-4)

    def test_first_impact_metrics_ignore_repeat_contacts(self):
        model = T1Policy()
        cfg = dict(terrain="toys", difficulty=0., stable=True, stair_velocity=True)
        stream = train.Stream.start(model, 2, cfg, 17)
        self.addCleanup(stream.envs.close)
        state, b = train.collect(model, stream, 6, compact=True)
        b["toy_events"][:3, 0] = 1
        b["toy_first_hit"][0, 0] = True
        b["toy_back_events"][2, 0] = 1  # Dirty on the way out already.
        b["toy_events"][5, 1] = b["toy_back_events"][5, 1] = 2
        b["toy_first_hit"][5, 1] = True
        stats = train.update(model, runner.make_optimizer(model, 1.e-5), state, b, 1, packed=True)
        self.assertEqual(stats["toy_first_hits"], 2)
        self.assertEqual(stats["toy_first_out_wait_hits"], 1)
        self.assertEqual(stats["toy_first_back_hits"], 1)
        self.assertEqual(stats["toy_events"], 5)
        self.assertEqual(stats["toy_back_events"], 3)
        self.assertTrue(np.isfinite(list(stats.values())).all())

    def test_legacy_resume_guard_and_transfer(self):
        with TemporaryDirectory() as root, redirect_stdout(StringIO()), redirect_stderr(StringIO()):
            src, dst = Path(root)/"legacy", Path(root)/"current"
            base = ["server", "--device", "cpu", "--workers", "0", "--no-tensorboard",
                    "--iterations", "1", "--steps", "6", "--epochs", "1", "--num-envs", "2",
                    "--challenge", "toys", "--waypoint"]
            runner.main(base + ["--out", str(src)])
            old = src/"latest.pt"
            data = torch.load(old, weights_only=True)
            self.assertEqual(data["training"].pop("toy_objective"), challenges.TOY_OBJECTIVE)
            torch.save(data, old)
            before = old.read_bytes()
            with self.assertRaises(SystemExit):
                runner.main(base + ["--out", str(src)])
            new = base + ["--out", str(dst)]
            runner.main(new + ["--init-from", str(old)])
            runner.main(new)
            state = torch.load(dst/"latest.pt", weights_only=True)
            self.assertEqual(state["training"]["toy_objective"], challenges.TOY_OBJECTIVE)
            self.assertEqual((state["iteration"], state["total_samples"]), (2, 24))
            self.assertEqual(old.read_bytes(), before)
