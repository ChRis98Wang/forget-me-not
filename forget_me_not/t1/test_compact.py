"""Fresh-only depth buffers must reproduce dense camera rollouts exactly."""
import unittest

import torch

from . import train
from .packed import packed_replay
from .policy import T1Policy


class CompactDepthTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    @torch.no_grad()
    def test_compact_partial_resets_and_rollout_boundaries(self):
        torch.manual_seed(4)
        model = T1Policy()
        streams = []
        for _ in range(2):
            stream = train.Stream.start(model, 3, dict(terrain="stones", camera="tof_main"), 73)
            self.addCleanup(stream.envs.close)
            stream.envs[0].max_steps = 2  # Forces growth past the nominal 10 Hz allocation.
            stream.envs[1].max_steps = 7
            streams.append(stream)
        for steps in (13, 9, 6):
            torch.manual_seed(steps)
            initial, dense = train.collect(model, streams[0], steps)
            torch.manual_seed(steps)
            state, compact = train.collect(model, streams[1], steps, compact=True)
            torch.testing.assert_close(initial, state)
            torch.testing.assert_close(streams[0].obs["depth"], streams[1].obs["depth"])
            self.assertNotIn("depth", compact)
            for name in dense.keys() - {"depth"}:
                torch.testing.assert_close(compact[name], dense[name], msg=name)
            frames = compact["depth_frames"]
            self.assertEqual(len(frames), dense["fresh"].sum(0).max().item())
            for i in range(len(state)):
                images = dense["depth"][dense["fresh"][:, i], i]
                torch.testing.assert_close(frames[:len(images), i], images)
                self.assertFalse(frames[len(images):, i].any())
            expected = train.replay(model, initial, dense)
            actual = packed_replay(model, state, compact)
            for name in expected:
                torch.testing.assert_close(actual[name], expected[name], rtol=1.e-4, atol=1.e-5, msg=name)

    @torch.no_grad()
    def test_compact_held_image_only(self):
        model = T1Policy()
        stream = train.Stream.start(model, 2, dict(terrain="flat"), 14)
        self.addCleanup(stream.envs.close)
        train.collect(model, stream, 1)
        initial, batch = train.collect(model, stream, 4, compact=True)
        self.assertFalse(batch["fresh"].any())
        self.assertEqual(len(batch["depth_frames"]), 1)
        self.assertFalse(batch["depth_frames"].any())
        out = packed_replay(model, initial, batch)
        logp = train._distribution(model, out["mean"]).log_prob(batch["raw"]).sum(-1)
        torch.testing.assert_close(logp, batch["old_logp"], rtol=1.e-5, atol=1.e-5)
