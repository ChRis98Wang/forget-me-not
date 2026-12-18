"""Checks for the five-dimensional T1 waypoint policy and velocity warm start."""
import unittest

import torch

from . import train
from .packed import packed_replay
from .policy import T1Policy


class WaypointPolicyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(27)

    def test_command_contract_and_strict_loading(self):
        source = T1Policy()
        waypoint = T1Policy(command_mode="waypoint")
        self.assertEqual(source.command_mode, "velocity")
        cmd = torch.tensor([[5., -2.5, .6, .8, 25.]])
        torch.testing.assert_close(waypoint.encode_command(cmd), torch.tensor([[1., -.5, .6, .8, .5]]))
        with self.assertRaises(ValueError):
            waypoint.encode_command(torch.zeros(1, 3))
        with self.assertRaises(ValueError):
            T1Policy(command_mode="unknown")
        with self.assertRaises(ValueError):
            source.load_transfer(waypoint.state_dict(), "waypoint")
        with self.assertRaises(ValueError):
            waypoint.load_transfer(waypoint.state_dict(), "velocity")
        with self.assertRaises(RuntimeError):
            waypoint.load_transfer(source.state_dict(), "waypoint")
        corrupt = source.state_dict()
        del corrupt["actor.odo_encoder.0.weight"]
        with self.assertRaises(RuntimeError):
            waypoint.load_transfer(corrupt, "velocity")
        for name, model in (("velocity", source), ("waypoint", waypoint)):
            restored = T1Policy(command_mode=name)
            restored.load_transfer(model.state_dict(), name)
            torch.testing.assert_close(restored.state_dict(), model.state_dict())

    def test_transfer_preserves_noncommand_weights_and_learns_waypoints(self):
        p, depth = torch.randn(2, 44), torch.rand(2, 42, 72)
        fresh = torch.tensor([True, False])
        height, velocity = torch.randn(2, 81), torch.randn(2, 3)
        cmd = torch.tensor([[3., -.5, .6, .8, 20.], [-2., .3, -.8, .6, 12.]])
        for profile in ("small", "paper"):
            with self.subTest(profile=profile):
                source = T1Policy(profile)
                waypoint = T1Policy(profile, "waypoint")
                saved = source.state_dict()
                waypoint.load_transfer(saved, "velocity")
                self.assertEqual(saved["actor.memory_encoder.0.weight"].shape[1], 111)
                self.assertEqual(waypoint.actor.odometer_input_dim, 44)
                with torch.no_grad():
                    reference = source.act(p, torch.zeros(2, 3), depth, fresh, source.initial(2))
                    baseline = source.value(p, torch.zeros(2, 3), height, velocity)
                out = waypoint.act(p, cmd, depth, fresh, waypoint.initial(2))
                value = waypoint.value(p, cmd, height, velocity)
                torch.testing.assert_close(out, reference)
                torch.testing.assert_close(value, baseline)
                (out[0].square().mean() + value.square().mean()).backward()
                for layer in (waypoint.actor.memory_encoder, waypoint.actor.residual_encoder, waypoint.critic):
                    self.assertFalse(layer[0].weight[:, 44:49].any())
                    self.assertTrue((layer[0].weight.grad[:, 44:49].abs().sum(0) > 0).all())

    def test_waypoint_packed_replay_matches_online_gradients(self):
        model = T1Policy(command_mode="waypoint", camera="tof_v25")
        distance = torch.tensor([.25, 3.125, 4., 5., 6.])
        encoded = model.encode_depth(distance)
        torch.testing.assert_close(encoded[[0, 1, 4]], torch.tensor([-1., 0., 1.]))
        self.assertTrue((encoded.diff() > 0).all())
        batch = dict(proprio=torch.randn(6, 2, 44), command=torch.randn(6, 2, 5, requires_grad=True),
                     fresh=torch.zeros(6, 2, dtype=torch.bool), depth=6*torch.rand(6, 2, 42, 72),
                     choice=torch.zeros(6, 2, model.actor.long_term_length, dtype=torch.bool),
                     done=torch.zeros(6, 2, dtype=torch.bool))
        batch["fresh"][[0, 5], 0] = True
        batch["fresh"][[0, 3], 1] = True
        batch["done"][2, 1] = True
        state = model.initial(2)
        online = train.replay(model, state, batch)
        packed = packed_replay(model, state, batch)
        torch.testing.assert_close(packed, online, atol=5.e-6, rtol=1.e-4)

        def gradient(record):
            return torch.autograd.grad(record["mean"].sum(), batch["command"])[0]

        grad = gradient(online)
        self.assertTrue((grad.abs().sum((0, 1)) > 0).all())
        torch.testing.assert_close(gradient(packed), grad, atol=2.e-6, rtol=1.e-4)
