"""GPU-compatible T1 observation tests, independent of Isaac Lab and MuJoCo."""
import unittest
from unittest.mock import patch

import numpy as np
import torch

from . import depth, lab_tof, vision_dr


class LabToFTests(unittest.TestCase):
    def test_v25_matches_numpy_for_full_and_policy_grids(self):
        rng = np.random.default_rng(92)
        z = rng.uniform(.25, 6., (5, 190, 288)).astype(np.float32)
        z[:, :8, :4] = np.nan
        z[:, -8:, -4:] = .03
        policy = np.full((5, 42, 72), 2., np.float32)
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            for x in (z, policy):
                sampler = lab_tof.ActiveToF(len(x), 42, device, enhanced=False)
                p = sampler.reset(np.ones(len(x), bool), 30_000)
                for i in range(3):
                    got = sampler.capture(torch.as_tensor(x, device=device))
                    want = vision_dr.corrupt(np, p, np.full(len(x), 5*i, np.int32), x, None)
                    np.testing.assert_allclose(got.cpu().numpy(), want, atol=2.e-6)
                    np.testing.assert_array_equal(sampler.latency().cpu().numpy(), p["latency"])

    def test_preserve_supported_small_obstacles_without_boundary_wrap(self):
        raw = torch.full((1, 190, 288), 2.)
        raw[:, 0:2, 0] = .8
        raw[:, 0, -1] = .5
        raw[:, -1, -1] = .5
        reduced = lab_tof.reduce_depth(raw)
        torch.testing.assert_close(reduced, lab_tof.reduce_depth(raw, enhanced=False))
        self.assertAlmostEqual(float(reduced[0, 0, 0]), .8, places=5)
        self.assertTrue(reduced[:, :, -1].eq(2).all())
        self.assertTrue(lab_tof.reduce_depth(torch.full_like(raw, float("nan"))).eq(6).all())

    def test_same_grid_and_reduction_with_or_without_extra_artifacts(self):
        raw = torch.full((2, 190, 288), 2.)
        raw[:, :5, :4] = .01
        raw[:, -2:, -1] = .8
        for enhanced in (False, True):
            info = lab_tof.describe("v25", "warp_terrain", enhanced=enhanced)
            self.assertTrue(info["full_grid"])
            self.assertEqual(info["resize"], vision_dr.describe("v25")["resize"])
            self.assertEqual("artifacts" in info, enhanced)
            sampler = lab_tof.ActiveToF(2, 42, "cpu", enhanced=enhanced)
            sampler.reset([1, 1])
            for name in ("strength", "hole_fraction", "pixel_drop", "sigma"):
                sampler.params[name].zero_()
            sampler.params["scale"].fill_(1.)
            with patch.object(lab_tof, "_RAW_CHUNK", 1):
                image = sampler.capture(raw)
            torch.testing.assert_close(image, lab_tof.reduce_depth(raw))
            self.assertTrue(image[:, 0, 0].eq(6.).all())
            self.assertAlmostEqual(float(image[0, -1, -1]), .8, places=5)

    def test_tilted_plane_is_reconstructed_at_policy_pixel_centres(self):
        def plane(h, w):
            y = (torch.arange(h, dtype=torch.float32)+.5)/h
            x = (torch.arange(w, dtype=torch.float32)+.5)/w
            return (.26 + 1.6*y[:, None] + .085*x).reciprocal()[None]
        raw = plane(190, 288)
        expected = plane(42, 72)
        torch.testing.assert_close(lab_tof.reduce_depth(raw), expected, atol=3e-6, rtol=1.e-6)
        rows, valid, *_ = lab_tof._tiles(raw.device)
        self.assertTrue(torch.equal(rows[valid.flatten()], torch.arange(190)))
        if torch.cuda.is_available():
            torch.testing.assert_close(lab_tof.reduce_depth(raw.cuda()).cpu(), expected)

    def test_dropouts_spikes_and_occlusion_do_not_interpolate(self):
        z = torch.full((1, 190, 288), 2.)
        z[:, :5, :4] = torch.nan
        z[:, 2, 6] = .3  # nearest-centre method would promote this outlier
        z[:, 1:3, 8] = .5
        z[:, -2:, -1] = .75
        reduced = lab_tof.reduce_depth(z)
        torch.testing.assert_close(reduced[0, 0, :4], torch.tensor([6., 2., .5, 2.]))
        self.assertAlmostEqual(float(reduced[0, -1, -1]), .75, places=5)
        self.assertTrue(torch.equal(lab_tof.reduce_depth(reduced), reduced))

    def test_reject_too_close_and_no_false_flying_pixels_on_inclined_plane(self):
        z = torch.full((1, 190, 288), .08)
        self.assertTrue(lab_tof.reduce_depth(z).eq(6.).all())
        y, x = lab_tof._pixels(True, z.device)
        z = (.18 + .005 * y).reciprocal().expand_as(z)
        exposed, _, lost = lab_tof._artifacts(z, y, x, torch.ones(1, 1, 1),
                                             torch.zeros_like(z), None, None, None)
        torch.testing.assert_close(exposed, z)
        self.assertFalse(lost.any())

    def test_chunking_capture_order_partial_reset_and_latency(self):
        z = torch.full((4, 190, 288), 1.5)
        z[:, 90:, 120:] = 2.4
        a = lab_tof.ActiveToF(4, 42, "cpu")
        b = lab_tof.ActiveToF(4, 42, "cpu")
        for sampler in (a, b):
            sampler.reset([1]*4, 30_000)
        ids = torch.tensor([2, 0, 3, 1])
        with patch.object(lab_tof, "_RAW_CHUNK", 2):
            out = a.capture(z)
        torch.testing.assert_close(out[ids], b.capture(z[ids], ids))
        check = torch.tensor([True, False, True, False])
        a.reset([0, 1, 0, 1], 30_000)
        self.assertTrue(a.previous[~check].eq(6).all())
        torch.testing.assert_close(a.latency(check), b.latency()[check])
        torch.testing.assert_close(a.capture(z[check], check), b.capture(z)[check])
        self.assertEqual(a.steps.tolist(), [10, 0, 10, 0])
        self.assertEqual(a.capture(z[:0], ids[:0]).shape, (0, 42, 72))

    def test_v25_large_depth_only_batch_preserves_noise_and_frame_order(self):
        raw = 6 * torch.rand(7, 190, 288, generator=torch.Generator().manual_seed(19))
        raw[:, :4, 5:9] = torch.nan
        ids = torch.tensor([3, 2, 4, 5, 1, 0, 6])
        a, b = (lab_tof.ActiveToF(7, 42, "cpu", enhanced=False) for _ in range(2))
        for sensor in (a, b):
            sensor.reset([1]*7, 30_000)
        expected = lab_tof.reduce_depth(raw)
        # Use a small limit to exercise a partially filled last chunk.
        with patch.object(lab_tof, "_RAW_CHUNK", 2):
            got = lab_tof.reduce_depth(raw)
            images = a.capture(raw, ids)
        torch.testing.assert_close(got, expected, atol=0., rtol=0.)
        torch.testing.assert_close(images, b.capture(raw, ids), atol=0., rtol=0.)
        torch.testing.assert_close(a.steps, b.steps)

    def test_heavy_envelope_low_signal_and_freeze(self):
        sampler = lab_tof.ActiveToF(12, 21, "cpu")
        sampler.reset([1]*12, 30_000)
        sampler.params["strength"].fill_(1.)
        z = torch.full((12, 42, 72), 1.5)
        normal = torch.zeros(12, 3, 42, 72)
        normal[:, 2] = 1.
        reflectance = torch.ones_like(z)
        reflectance[:, :, :36] = .01
        result = sampler.capture(z, normals=normal, reflectance=reflectance, speed=torch.ones(12))
        dark, light = (float(t.eq(6).float().mean()) for t in result.chunk(2, dim=-1))
        self.assertGreater(dark, light + .2)
        frozen = jitter = False
        for _ in range(40):
            ticks = sampler.latency()
            self.assertTrue(((ticks >= 2) & (ticks <= 6)).all())
            jitter |= bool((ticks != sampler.params["latency"]).any())
            previous = result
            result = sampler.capture(z)
            frozen |= bool((result == previous).flatten(1).all(1).any())
        self.assertTrue(frozen and jitter)
        sampler.reset([1]*12, 0)
        self.assertTrue(sampler.capture(torch.zeros_like(z)).eq(6).all())

    def test_invalid_shapes(self):
        sampler = lab_tof.ActiveToF(2, 21, "cpu")
        sampler.reset([1, 1])
        z = torch.ones(2, 42, 72)
        with self.assertRaises(ValueError):
            sampler.capture(z, ids=torch.tensor([1]))
        with self.assertRaises(ValueError):
            sampler.capture(z, normals=z)
        with self.assertRaises(ValueError):
            lab_tof.reduce_depth(torch.ones(2, 190, 190))


class LabToFIntegration(unittest.TestCase):
    @staticmethod
    def _save(path, enhanced):
        from .policy import T1Policy
        env = dict(terrain="bridge", camera="tof_v25", vision_dr="v25", vision_steps=30_000,
                   frequency=1.65, duty=.60, stair_velocity=True)
        checkpoint = dict(profile="small", env=env, model=T1Policy(camera="tof_v25").state_dict())
        if enhanced:
            checkpoint["training"] = {"lab_tof": "enhanced"}
        torch.save(checkpoint, path)

    def test_checkpoint_hardware_is_deterministic_without_artificial_noise(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from .inference import T1Controller

        raw = np.full((190, 288), 2., np.float32)
        raw[:2, 0] = .8
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "actor.pt"
            for enhanced in (False, True):
                self._save(path, enhanced)
                controller = T1Controller.from_checkpoint(path)
                with patch.object(lab_tof.ActiveToF, "capture", side_effect=AssertionError("synthetic noise")):
                    first, _, fresh = controller._frame(0., raw, 0.)
                    again, _, _ = controller._frame(.1, raw, .1)
                self.assertTrue(fresh)
                self.assertTrue(torch.equal(first, again))
                torch.testing.assert_close(first, lab_tof.reduce_depth(torch.from_numpy(raw[None])))
                self.assertAlmostEqual(float(first[0, 0, 0]), .8, places=5)

    def test_native_clean_full_grid_and_reduction(self):
        from .env import T1Env

        env = T1Env(terrain="toys", camera="tof_v25")
        env.use_enhanced_tof()
        obs = env.reset()
        raw = depth.render(env.model, env.data, camera="tof_v25", raw=True)
        self.assertEqual(raw.shape, (190, 288))
        processed = depth.render(env.model, env.data, camera="tof_v25")
        np.testing.assert_allclose(depth.preprocess_tof(raw, camera="tof_v25"), processed, atol=1.e-6)
        np.testing.assert_array_equal(obs["depth"], lab_tof.reduce_depth(torch.from_numpy(raw[None]))[0])
        # The near bottom row sees the floor. Its normal must include pitch,
        # even with no roll/yaw perturbation. The top row sees empty sky.
        _, normal, signal = depth.render(env.model, env.data, camera="tof_v25", raw=True,
                                         reflectance=np.full(env.model.ngeom, .55, np.float32))
        pitch = np.deg2rad(env.pitch_deg)
        np.testing.assert_allclose(normal[:, -1, 144], [0., -np.cos(pitch), -np.sin(pitch)], atol=1.e-6)
        self.assertAlmostEqual(float(signal[-1, 144]), .55)
        self.assertEqual(float(signal[0, 144]), 0.)
        with self.assertRaises(ValueError):
            T1Env(camera="tof_v25", vision_dr="strong").use_enhanced_tof()

    def test_enhanced_checkpoint_evaluation_with_and_without_corruption(self):
        from contextlib import redirect_stdout
        import io
        import json
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from . import evaluate
        from .env import T1Env

        original_reset = T1Env.reset
        def short_episode(env):
            obs = original_reset(env)
            env.max_steps = 6  # two actual 10 Hz frames and intervening 50 Hz ticks
            return obs

        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        with TemporaryDirectory() as tmp, patch.object(T1Env, "reset", short_episode):
            path = Path(tmp) / "actor.pt"
            self._save(path, True)
            for mode in ("v25", "off"):
                with redirect_stdout(io.StringIO()) as stream:
                    evaluate.main(["--checkpoint", str(path), "--episodes", "1", "--vision-dr", mode])
                report = json.loads(stream.getvalue())
                self.assertEqual(report["vision_randomization"]["lab_tof"], "enhanced")
                self.assertNotIn("lab_tof", report["env"])
                self.assertEqual("vision_sample" in report["episodes"][0], mode == "v25")
                self.assertEqual(report["episodes"][0]["steps"], 6)
