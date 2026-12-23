"""Parity checks for the optional Warp exposure path of Toy distillation."""
import importlib.util
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from . import lab_tof

if importlib.util.find_spec("warp"):
    import warp as wp

    from . import distill_tof
    from .distill_camera import ToyCamera
else:
    ToyCamera = None


@unittest.skipIf(ToyCamera is None, "optional Warp runtime missing")
class FusedV25Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        wp.init()
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def test_counter_order_noise_missing_returns_and_planes(self):
        ref, fast = [lab_tof.ActiveToF(10, 42, "cpu") for _ in range(2)]
        generator = torch.Generator().manual_seed(304)
        ids = torch.tensor([0, 8, 2, 5, 4, 1, 6, 3])
        z = torch.rand(len(ids), *lab_tof._RAW, generator=generator) * 4 + .25
        z[1] = 2.
        z[2] = torch.arange(len(z[2])).view(-1, 1) * .01 + 1.
        z[3, :, :140] = 1.5
        z[4:, 20:70, :260] = 1.45
        z[5, :40] = float("nan")
        z[6, :70] = float("inf")
        z[7, :10] = .1
        z[7, 10:13, 75:77] = .52
        normals = torch.rand(len(ids), 3, *z.shape[1:], generator=generator)
        rho = torch.rand(z.shape, generator=generator)
        motion = torch.rand(len(ids), generator=generator)
        out = fast.previous.clone()
        for tick in (0, 14_872, 30_000):
            mask = np.ones(10, bool)
            ref.reset(mask, tick)
            fast.reset(mask, tick, packed=True)
            for key in ref.params:
                self.assertTrue(torch.equal(ref.params[key], fast.params[key]))
            for _ in range(2):
                ref.capture(z, ids, normals=normals, reflectance=rho, speed=motion)
                for s in (slice(4, None), slice(0, 4)):
                    distill_tof.deliver(fast, z[s], ids[s], normals[s], rho[s], motion[s], out, None)
                torch.testing.assert_close(out, ref.previous, atol=3.e-6, rtol=0.)
                self.assertTrue(torch.equal(out, fast.previous))
                self.assertTrue(torch.equal(fast.steps, ref.steps))

    def _camera(self, mesh, device):
        toy = SimpleNamespace(x=.80, y=.05, a=.04, b=.04, h=.08, kind="sphere")
        ref = ToyCamera([toy], 4, device, 34, mesh=mesh)
        fast = ToyCamera([toy], 4, device, 34, mesh=mesh, fused_tof=True)
        p = torch.tensor([[0., 0., .4]], device=device).repeat(4, 1)
        r = torch.eye(3, device=device).expand(4, 3, 3)
        for tick in range(41):
            p[:, 0] = tick * .005
            reset = [False, False, tick == 17, False]
            expected, fresh = ref.capture(p, r, p, reset, 30_000 + tick)
            image, actual = fast.capture(p, r, p, reset, 30_000 + tick)
            self.assertTrue(torch.equal(fresh, actual))
            self.assertEqual(ref.fresh_ids, fast.fresh_device_ids.tolist())
            self.assertTrue(torch.equal(ref.visual.steps, fast.visual.steps))
            self.assertTrue(torch.equal(ref.depth_age_s, fast.depth_age_s))
            torch.testing.assert_close(image, expected, atol=4.e-6, rtol=0.)
            if tick == 0:
                snapshot = image
                initial = expected.clone()
        torch.testing.assert_close(snapshot, initial, atol=4.e-6, rtol=0.)

    def test_legacy_and_synchronized_exposures(self):
        self._camera(False, "cpu")
        self._camera(True, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "Requires CUDA")
    def test_cuda_stream(self):
        stream = torch.cuda.Stream()
        shared = wp.stream_from_torch(stream)
        with torch.cuda.stream(stream), wp.ScopedStream(shared):
            self._camera(True, "cuda:0")
