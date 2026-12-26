"""Offline Q1 replay checks with actor-only synthetic recordings."""

from dataclasses import asdict
import json
import os
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from q1_core import ACTOR_SHAPES, NOMINAL, Camera, action_target
from q1_core.registry import INPUT_VERSION

from .__main__ import SCHEMA, _agent
from .family import FAMILY
from .shadow import read_recording, replay, write_predictions


CAMERA = Camera(width=10, height=8)


def _packets():
    arrays = {key: np.zeros((4, 2, *(shape or (CAMERA.height, CAMERA.width))), dtype=np.float32)
              for key, shape in ACTOR_SHAPES.items()}
    arrays["age"][..., 0] = [[0.0, 0.0], [0.02, 0.02], [0.04, 0.04], [0.0, 0.06]]
    arrays["valid"][..., 0] = [[1, 1], [1, 1], [0, 1], [1, 1]]
    arrays["depth"] = np.broadcast_to(arrays["valid"][..., None], (4, 2, CAMERA.height, CAMERA.width)).copy()
    arrays["imu"][..., 5] = -1.0
    arrays["q"] += NOMINAL
    arrays["gait"][..., 1:] = 1.0
    arrays["reset"] = np.asarray([[True, True], [False, False], [False, False], [True, False]])
    return arrays


class RecordingTests(unittest.TestCase):
    def test_legacy_and_native_shapes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sensor.npz"
            original = _packets()
            np.savez(path, **original)
            raw, reset, batched = read_recording(path, CAMERA)
            self.assertTrue(batched)
            np.testing.assert_array_equal(original["reset"], reset)
            np.testing.assert_array_equal(original["depth"], raw["depth"])
            np.savez(path, **{key: value[:, 0] for key, value in original.items() if key != "reset"})
            raw, reset, batched = read_recording(path, CAMERA)
            self.assertFalse(batched)
            self.assertEqual((4, 1, 8, 10), raw["depth"].shape)
            np.testing.assert_array_equal([True, False, False, False], reset[:, 0])

    def test_rejects_privileged_fields_and_bad_arrays(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sensor.npz"
            packets = _packets()
            bad = (
                {"critic": np.zeros((4, 2, 12), dtype=np.float32)},
                {"q": packets["q"].astype(np.float64)},
                {"depth": packets["depth"][..., :-1]},
                {"depth": -packets["depth"]},
                {"valid": np.zeros_like(packets["valid"])},
                {"age": np.full_like(packets["age"], np.nan)},
                {"reset": np.zeros_like(packets["reset"])},
                {"q": np.asarray([None], dtype=object)},
            )
            for changes in bad:
                with self.subTest(keys=list(changes)):
                    np.savez(path, **dict(packets, **changes))
                    with self.assertRaises(ValueError):
                        read_recording(path, CAMERA)


@unittest.skipUnless(os.environ.get("Q1_MODEL"), "requires Q1_MODEL")
class NativeReplayTests(unittest.TestCase):
    def test_batched_replay_and_output_agree_with_serial_actor(self):
        model = Path(os.environ["Q1_MODEL"])
        settings = dict(task="flat", device="cpu", num_envs=2, lr=3e-4, epochs=1)
        agent = _agent(model, CAMERA, settings)
        packets = _packets()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            torch.save(dict(schema=SCHEMA, family=FAMILY, actor_input_version=INPUT_VERSION,
                            camera=asdict(CAMERA), settings=settings, agent=agent.state_dict()), root / "latest.pt")
            raw = root / "sensor.npz"
            np.savez(raw, **packets)
            batch = replay(root, model, raw)
            self.assertEqual((4, 2, 22), batch["action"].shape)
            np.testing.assert_allclose(batch["action"][0, 0], batch["action"][3, 0], rtol=0, atol=3e-7)
            for env in range(2):
                np.savez(raw, **{key: value[:, env] for key, value in packets.items()})
                serial = replay(root, model, raw)
                np.testing.assert_allclose(batch["action"][:, env], serial["action"], rtol=0, atol=3e-7)
                np.testing.assert_allclose(batch["joint_target_rad"][:, env], serial["joint_target_rad"], rtol=0, atol=3e-7)
            target = action_target(batch["action"][0, 0])
            np.testing.assert_array_equal(batch["joint_target_rad"][0, 0], target)
            output = root / "predictions.npz"
            write_predictions(output, batch)
            with self.assertRaises(FileExistsError):
                write_predictions(output, batch)
            with np.load(output, allow_pickle=False) as loaded:
                self.assertEqual(set(batch), set(loaded.files))
                np.testing.assert_array_equal(loaded["action"], batch["action"])
            output = root / "predictions.jsonl"
            write_predictions(output, batch)
            rows = list(map(json.loads, output.read_text().splitlines()))
            self.assertEqual(3, rows[-1]["tick"])
            self.assertEqual([True, False], rows[-1]["reset"])


if __name__ == "__main__":
    unittest.main()
