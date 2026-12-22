"""Long-context checks for the T1 waypoint actor, with no simulator labels."""
import unittest

import torch

from .packed import packed_replay
from .policy import T1Policy


class FMNContextTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(112)

    @torch.no_grad()
    def test_paper_token_at_camera_rate(self):
        model = T1Policy("paper", "waypoint", "tof_v25")
        actor = model.actor
        self.assertEqual((actor.recent_length, actor.long_term_length), (40, 160))
        self.assertEqual(len(actor.layers), 6)
        p = torch.randn(1, 44)
        c = torch.tensor([[2., -.5, .6, .8, 25.]])
        d = torch.rand(1, 42, 72) + .5
        tokens = []
        handle = actor.memory_encoder.register_forward_hook(
            lambda module, args, output: tokens.append((args[0], output)))
        self.addCleanup(handle.remove)
        _, state, _ = model.act(p, c, d, torch.tensor([True]), model.initial(1))
        features, token = tokens[0]
        self.assertEqual(features.shape, (1, 44 + 5 + 64))
        torch.testing.assert_close(features[:, :44], p * model.scale)
        torch.testing.assert_close(features[:, 44:49], torch.tensor([[.4, -.1, .6, .8, .5]]))
        self.assertEqual(token.shape, (1, 256))
        cache, _, held, _ = actor._unpack(state[None])
        torch.testing.assert_close(cache[:, 0, -1], actor.embedding(token))
        # Intermediate proprioception still updates the GRU and residual path.
        for _ in range(4):
            _, state, _ = model.act(p + .1, c, d, torch.tensor([False]), state)
        self.assertEqual(len(tokens), 1)
        latest, _, readout, _ = actor._unpack(state[None])
        torch.testing.assert_close(latest, cache)
        torch.testing.assert_close(readout, held)

    def test_long_ablation_preserves_recent_entries_gru_and_last_depth(self):
        from .evaluate import _clear_long_term
        model = T1Policy("small", "waypoint", "tof_v25")
        a = model.actor
        state = model.initial(1).fill_(1.)
        self.assertEqual(_clear_long_term(a, state), 160)
        self.assertEqual(_clear_long_term(a, state), 0)
        cache, flags, held, _ = a._unpack(state[None])
        _, n, timestamps, scores = a._split_selection(state)
        self.assertTrue(n.all() and held.all())
        self.assertTrue(state[:, a.state_dim-a.odometer_side_state_dim:].all())
        for data in (cache.transpose(2, 3), flags, timestamps, scores, a._split_pose(state)):
            self.assertFalse(data[..., :160].any())
            self.assertTrue(data[..., 160:].all())

    def test_512_step_replay_and_long_term_credit(self):
        # Two layers let us isolate the long-term path. Without slot promotion
        # the oldest frame cannot reach the last readout even via another token.
        model = T1Policy("small", "waypoint", "tof_v25")
        steps, reset = 512, 250
        fresh = torch.zeros(steps, 2, dtype=torch.bool)
        fresh[::5] = True
        done = torch.zeros_like(fresh)
        done[reset - 1, 1] = True
        images = torch.rand(int(fresh[:, 0].sum()), 2, 42, 72) + .5
        proprio = torch.randn(steps, 2, 44)
        command = torch.tensor([1., .1, .6, .8, 25.]).repeat(steps, 2, 1)
        command[..., 4] -= torch.arange(steps)[:, None] * .02
        # Carry an actual observation across the rollout boundary. Record the
        # online model's own slot choices, including the partial episode reset.
        expected, choices = [], []
        with torch.no_grad():
            _, initial, _ = model.act(proprio[0], command[0], images[-1], fresh[0], model.initial(2))
            state = initial
            for i in range(steps):
                mean, state, aux = model.act(proprio[i], command[i], images[i // 5], fresh[i], state)
                expected.append(mean)
                choices.append(aux["choice"])
                if done[i].any():
                    state = state.masked_fill(done[i, :, None], 0.)
        batch = dict(proprio=proprio.requires_grad_(), command=command.requires_grad_(),
                     depth_frames=images.requires_grad_(), fresh=fresh, done=done,
                     choice=torch.stack(choices))
        self.assertTrue(batch["choice"][200, 0].any())  # first in-rollout token promoted
        initial.requires_grad_()
        out = packed_replay(model, initial, batch)
        torch.testing.assert_close(out["mean"], torch.stack(expected), atol=5.e-6, rtol=1.e-4)
        # The final step holds the readout of frame 102. A loss on this step's
        # actions must train the older fused tokens, including all five commands.
        grad, gp, gc, past = torch.autograd.grad(
            out["mean"][-1].sum(), (images, proprio, command, initial), allow_unused=True)
        self.assertIsNone(past)
        self.assertTrue(grad[0, 0].any())
        self.assertTrue(gp[0, 0].any())
        self.assertTrue((gc[0, 0] != 0).all())
        self.assertFalse(grad[:reset // 5, 1].any())
        self.assertTrue(grad[reset // 5, 1].any())
        # Negative control: skip all promotions while keeping sensor data fixed.
        fifo = packed_replay(model, initial, dict(batch, choice=torch.zeros_like(batch["choice"])))
        grad_fifo, = torch.autograd.grad(fifo["mean"][-1].sum(), (images,))
        self.assertFalse(grad_fifo[0, 0].any())
        self.assertTrue(grad_fifo[-1, 0].any())
