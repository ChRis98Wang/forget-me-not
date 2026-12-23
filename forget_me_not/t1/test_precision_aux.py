"""Precision walking adds training targets, leaving the FMN actor input intact."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from . import gait, train, waypoint
from .inference import T1Controller
from .policy import T1Policy
from .test_inference import _tick


class PrecisionAuxTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(32)
        self.model = T1Policy("small", "waypoint", "tof_v25")
        self.model.enable_fmn_toys(precision_walk=True)

    def test_camera_only_loss_and_segmentation(self):
        fresh = torch.tensor([[1, 1, 0], [0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=torch.bool)
        b = dict(fresh=fresh, done=torch.zeros_like(fresh))
        sch = train._frame_schedule(b, 2)
        target = torch.full((4, 3, 196), float("nan"))
        target[fresh] = .06
        target[2, 1] = -.06
        pred = torch.zeros(3, 2, 196, requires_grad=True)
        loss, stats = train.clearance_loss(pred, target, sch)
        self.assertTrue(torch.isfinite(loss))
        self.assertEqual(float(stats["clearance_valid"]), .25)
        loss.backward()
        self.assertFalse(pred.grad[~sch.valid].any())
        self.assertTrue((pred.grad[0, 0] < 0).all())
        self.assertTrue((pred.grad[1, 1] > 0).all())
        # An additional frame in the second lane must not double its weight.
        torch.testing.assert_close(pred.grad[0].abs().sum(), pred.grad[1].abs().sum())
        sch = train._frame_schedule(dict(b, fresh=fresh & False), 1)
        empty, stats = train.clearance_loss(pred[:, :1], target, sch)
        self.assertEqual(float(empty.detach()), 0.)
        self.assertTrue(all(torch.isfinite(x) for x in stats.values()))

    def test_no_privileged_input_and_ppo(self):
        model = self.model
        # A small native rollout supplies a real asynchronous, partially reset
        # sensor stream. Inject the new Lab-only labels and counts for replay.
        cfg = dict(camera="tof_v25", terrain="toys", stable=True, difficulty=.4, command_mode="waypoint")
        stream = train.Stream.start(model, 4, cfg, 42)
        self.addCleanup(stream.envs.close)
        stream.envs[1].max_steps = 6
        s, b = train.collect(model, stream, 12, compact=True)
        b["clearance"] = torch.rand(12, 4, 196) * .12 - .06
        b["segment_done"] = b["done"].clone()
        b["segment_done"][3, 0] = True
        b["front_landings"] = b["segment_done"].int() * 4
        b["front_unsafe"] = b["segment_done"].int()
        b["rear_hits"] = b["segment_done"].int() * 2
        b["distance_m"] = b["segment_done"].float() * 2.5
        b["clean_distance_m"] = b["distance_m"]
        b["target_speed_mps"] = torch.full_like(b["distance_m"], .5)
        b["measured_speed_mps"] = torch.full_like(b["distance_m"], .45)
        b["goal_outside_fov"] = torch.zeros_like(b["done"])
        b["goal_outside_fov"][:, 2] = True
        out = train.packed_replay(model, s, b)
        altered = dict(b, clearance=torch.randn_like(b["clearance"]), height=torch.randn_like(b["height"]))
        alt = train.packed_replay(model, s, altered)
        for key in ("mean", "toy_logits", "clearance_frames"):
            torch.testing.assert_close(alt[key], out[key], rtol=0, atol=0)
        schedule = train._frame_schedule(b, len(b["depth_frames"]))
        loss, _ = train.clearance_loss(out["clearance_frames"], b["clearance"], schedule)
        loss.backward()
        for module in (model.toy_clearance, model.actor.layers, model.actor.observation_encoders,
                       model.actor.memory_encoder, model.actor.down_projection):
            self.assertTrue(any(p.grad is not None and p.grad.any() for p in module.parameters()))
        for module in (model.critic, model.toy_occ, model.actor.residual_encoder, model.actor.module):
            self.assertTrue(all(p.grad is None for p in module.parameters()))
        self.assertTrue(all(p.grad is None for k, p in model.actor.named_parameters() if k.startswith("odo_")))
        old = model.toy_clearance.weight.detach().clone()
        opt = train.make_optimizer(model, 1.e-5)
        stats = train.update(model, opt, s, b, 1, 1, packed=True, minibatches=2)
        self.assertEqual(stats["ppo_steps"], 2.)
        self.assertGreater(stats["clearance_loss"], 0.)
        self.assertGreater(stats["clearance_mae_mm"], 0.)
        self.assertEqual(stats["episodes"], stats["walk_resets"] + 1)
        self.assertEqual(stats["front_unsafe_per_100"], 25.)
        self.assertEqual(stats["rear_hits_per_10m"], 8.)
        self.assertEqual(stats["goal_outside_fov_rate"], .25)
        self.assertAlmostEqual(stats["mean_target_speed_mps"], .50)
        self.assertAlmostEqual(stats["mean_measured_speed_mps"], .45)
        self.assertFalse(torch.equal(old, model.toy_clearance.weight))

    def test_deploy_without_training_heads(self):
        cfg = dict(camera="tof_v25", terrain="toys", command_mode="waypoint", frequency=1.65,
                   duty=.60, stable=True, precision_walk=True, waypoint_forward_cap=1., adaptive_speed=True)
        ckpt = dict(profile="small", env=cfg, curriculum={"level": 9},
                    training=dict(fmn_toys=True, precision_walk=True),
                    model=self.model.state_dict())
        with TemporaryDirectory() as d:
            path = Path(d)/"walk.pt"
            torch.save(ckpt, path)
            ctrl = T1Controller.from_checkpoint(path)
        self.assertTrue(ctrl.precision_walk)
        self.assertFalse(ctrl.policy.precision_walk)
        self.assertFalse(ctrl.policy.fmn_toys)
        self.assertIsNone(ctrl.policy.critic)
        for k, v in ctrl.policy.state_dict().items():
            torch.testing.assert_close(v, ckpt["model"][k], rtol=0, atol=0)
        # The actor sees the projected XY and deadline. Heading is unchanged.
        cmd = np.array([-6., 8., 1., 0., 20.])
        projected = np.array([-3., 4., 1., 0., 11.], np.float32)
        expected = gait.GaitState()
        captured = []
        hook = ctrl.policy.actor.residual_encoder.register_forward_pre_hook(
            lambda module, args: captured.append(args[0][:, 44:49]))
        self.addCleanup(hook.remove)
        for i in range(22):
            angles = _tick(ctrl, i*gait.DT, i*gait.DT if i % 5 == 0 else None, command=cmd)
            cmd3 = waypoint.walk_velocity(np, projected, .2, 1., forward_cap=1., previous=expected.speed)
            expected = gait.walk_advance(expected, cmd3, 1.65)
            ref = gait.walk_reference(expected, cmd3, 1.65, .60)
            target = np.clip(ref + gait.SCALE * ctrl.prev, gait.LIMITS[:, 0], gait.LIMITS[:, 1])
            np.testing.assert_allclose(angles, target, atol=1e-6)
            self.assertAlmostEqual(ctrl.state.speed, expected.speed, places=5)
        torch.testing.assert_close(captured[0][0], torch.as_tensor(projected) * ctrl.policy.waypoint_scale)
        np.testing.assert_array_equal(cmd, [-6., 8., 1., 0., 20.])

        for seconds, projected_time in [(0., 0.), (26., 14.)]:
            with self.subTest(seconds=seconds):
                ctrl.reset()
                _tick(ctrl, 0., 0., command=[-10., 0., 0., 1., seconds])
                projected = torch.tensor([-5., 0., 0., 1., projected_time])
                torch.testing.assert_close(captured[-1][0], projected * ctrl.policy.waypoint_scale)
                if seconds == 0.:
                    self.assertEqual(ctrl.state.speed, 0.)
                    self.assertEqual(ctrl.state.phase, 0.)
                else:
                    # Straight back with the nose held forward. Projection
                    # preserves the requested pace once the ramp settles.
                    cmd3 = waypoint.walk_velocity(np, projected.numpy(), .2, 1., forward_cap=1., previous=.8)
                    np.testing.assert_allclose(cmd3, [-10./24., 0., 0.], atol=1.e-6)
                    self.assertGreater(ctrl.state.speed, 0.)
