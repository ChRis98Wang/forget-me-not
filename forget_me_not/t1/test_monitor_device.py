"""CUDA ordinals, tensorboard-only logs, and best-effort live identification."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import monitor_device as md


class DeviceTests(unittest.TestCase):
    def test_selected_card_survives_serialization(self):
        cuda = Mock()
        cuda.get_device_properties.return_value.uuid = "12345678-1234-abcd-abcd-123456789abc"
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "4, 7", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                                     "UNRELATED": "not-for-logging"}):
            runtime = md.launch_metadata("cuda:1", cuda)
        cuda.get_device_properties.assert_called_once_with(1)
        self.assertEqual(runtime["physical_device_hint"], "7")
        self.assertEqual(runtime["cuda_visible_devices"], "4,7")
        self.assertEqual(runtime["cuda_device_order"], "PCI_BUS_ID")
        self.assertEqual(runtime["gpu_uuid"], "GPU-12345678-1234-abcd-abcd-123456789abc")
        self.assertNotIn("not-for-logging", json.dumps(runtime))
        config = dict(device="cuda:1", runtime=json.loads(json.dumps(runtime)))
        self.assertEqual(md.device_for_run(config, Path(".")),
                         dict(label="GPU 7", host=runtime["host"], pid=os.getpid(), inferred=False))
        with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "6"}):
            resumed = md.launch_metadata("cuda:0", cuda)
        self.assertEqual(resumed["physical_device_hint"], "6")

    def test_cpu_and_missing_cuda_mapping(self):
        cuda = Mock()
        cuda.get_device_properties.side_effect = RuntimeError("UUID unavailable")
        cpu = md.launch_metadata("cpu", cuda)
        cuda.get_device_properties.assert_not_called()
        self.assertEqual(md.device_for_run(dict(device="cpu", runtime=cpu), Path("."))["label"], "CPU")
        self.assertIsNone(cpu["gpu_uuid"])
        for mask, label in [("", "cuda:0"), ("GPU-abcd", "GPU-abcd"), ("MIG-GPU-abcd/1/2", "MIG-GPU-abcd/1/2")]:
            with patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": mask}):
                runtime = md.launch_metadata("cuda:0", cuda)
            config = dict(device="cuda:0", runtime=runtime)
            self.assertEqual(md.device_for_run(config, Path("."))["label"], label)
        self.assertEqual(md.device_for_run({}, Path("."))["label"], "—")

    @unittest.skipUnless(hasattr(os, "getuid"), "Linux process lookup")
    def test_legacy_process_requires_lock_metrics_and_unique_gpu(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            run = root / "run"
            run.mkdir()
            lock = run / ".training.lock"
            lock.touch()
            stat = lock.stat()
            key = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"
            (root / "locks").write_text(f"44: FLOCK ADVISORY WRITE 42 {key} 0 EOF\n")
            fds = root / "42" / "fd"
            fds.mkdir(parents=True)
            (fds / "1").symlink_to("/dev/nvidia7")
            (fds / "2").symlink_to("/dev/nvidiactl")
            config = dict(device="cuda:0")
            with patch.object(md, "_PROC", root):
                md._writers.cache_clear()
                self.addCleanup(md._writers.cache_clear)
                self.addCleanup(md._legacy_device.cache_clear)
                def inspect():
                    md._legacy_device.cache_clear()
                    return md.device_for_run(config, run)

                self.assertEqual(inspect()["label"], "cuda:0")
                (fds / "3").symlink_to(run / "metrics.jsonl")
                self.assertEqual(inspect(), dict(label="GPU 7", host=md.socket.gethostname(),
                                                 pid=42, inferred=True))
                (fds / "4").symlink_to("/dev/nvidia5")
                self.assertEqual(inspect()["label"], "cuda:0")
