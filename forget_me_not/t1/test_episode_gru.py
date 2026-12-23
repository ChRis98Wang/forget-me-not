"""Check packed, reset-separated odometry against the original per-cut recurrence."""
import unittest

import numpy as np
import torch

from .packed import _episode_gru


class EpisodeGRUTests(unittest.TestCase):
    def verify(self, device):
        torch.manual_seed(48)
        for t, n, prob in ((1, 3, 0.), (8, 7, 1.), (15, 4, .45), (32, 12, .05), (4, 1, .5)):
            with self.subTest(ticks=t, envs=n, rate=prob):
                done = np.random.default_rng(7).random((t-1, n)) < prob
                net = torch.nn.GRU(6, 9, device=device)
                x = torch.randn(t, 2*n, 6, device=device, requires_grad=True)
                h = torch.randn(2*n, 9, device=device, requires_grad=True)
                ref, state = [], h[None]
                for i, step in enumerate(x):
                    if i:
                        state = state * torch.as_tensor(~done[i-1], device=device).repeat(2)[:, None]
                    out, state = net(step[None], state)
                    ref.append(out)
                ref = torch.cat(ref)
                weights = list(net.parameters())
                actual = _episode_gru(x, h, weights, True, done)
                torch.testing.assert_close(actual, ref, rtol=2.e-4, atol=1.e-5)
                probe = torch.randn_like(ref)
                gradients = [torch.autograd.grad((y*probe).sum(), [x, h, *weights]) for y in (ref, actual)]
                for a, b in zip(*gradients):
                    torch.testing.assert_close(a, b, rtol=5.e-4, atol=5.e-5)

    def test_resets(self):
        self.verify("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for cuDNN")
    def test_cuda(self):
        self.verify("cuda")
