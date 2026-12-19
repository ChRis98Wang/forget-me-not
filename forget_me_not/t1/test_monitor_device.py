"""CUDA ordinals, tensorboard-only logs, and best-effort live identification."""
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from . import monitor_device as md


class BindingTests(unittest.TestCase):
    uuid = "GPU-12345678-1234-abcd-abcd-123456789abc"
    other = "GPU-22345678-1234-abcd-abcd-123456789abc"

    @staticmethod
    def run_info(name, recorded=None, status="fresh", host="node", **details):
        device = dict(recorded=recorded, host=host, **details)
        return dict(id="id-" + name, name=name, status=status, device=device)

    def test_uuid_priority_and_manual_label_are_independent(self):
        runs = [
            self.run_info("verified", "GPU 0", uuid=self.uuid, mapped=True, label="GPU 2"),
            self.run_info("wrong", self.uuid, uuid=self.other, mapped=True, label="GPU 4"),
            self.run_info("numeric", "GPU 4", inferred=True),
            self.run_info("mask", self.uuid, status="done"),
            self.run_info("prefix", self.uuid[:10], status="done"),
            self.run_info("mapped", mapped=True, label="GPU 4", logical="cuda:0"),
        ]
        plan = {r["name"]: "4@" + self.uuid.upper() for r in runs}
        results = md.device_bindings(runs, plan)
        self.assertEqual([item["verified"] for item in results], ["GPU 4", None, None, "GPU 4", None, None])
        self.assertEqual([item["issues"] for item in results], [
            ["label_conflict"], ["uuid_mismatch"], ["uuid_unknown"], [], ["uuid_unknown"], ["uuid_unknown"]
        ])

    def test_fresh_jobs_share_by_uuid_then_by_host_and_numeric_card(self):
        runs = [
            self.run_info("a", "GPU 0", uuid=self.uuid),
            self.run_info("b", "GPU 0", uuid=self.other),
            self.run_info("c", "GPU 0", host="other"),
            self.run_info("stale", "GPU 0", status="stale", uuid=self.uuid),
            self.run_info("other", "GPU 1", host="container", uuid=self.uuid.upper()),
            self.run_info("label", mapped=True, label="GPU 0", logical="cuda:0"),
        ]
        # The plan covers just one task. Every fresh task still participates in the check.
        first = md.device_bindings(runs, {"a": "0"})
        self.assertEqual([r["issues"] for r in first], [["shared"], [], [], [], ["shared"], ["unknown"]])
        runs.append(self.run_info("legacy", "GPU 0", inferred=True))
        second = md.device_bindings(runs, {"a": "0"})
        self.assertEqual([r["issues"] for r in second],
                         [["shared"], ["shared"], [], [], ["shared"], ["unknown"], ["shared"]])

    def test_missing_ambiguous_and_duplicate_plan_names(self):
        runs = [self.run_info("one/task", "GPU 0"), self.run_info("two/task", "GPU 4"),
                self.run_info("one/trial", "GPU 7")]
        plan = {"task": "0", "missing": "6", "trial": "7", "one/trial": "4"}
        results = md.device_bindings(runs, plan)
        self.assertEqual([item["issues"] for item in results], [[], [], ["duplicate"], ["ambiguous"], ["missing"]])
        self.assertEqual(results[2]["plan"], "GPU 7")
        self.assertEqual(results[-1], dict(id=None, name="missing", plan="GPU 6", uuid=None,
                                          verified=None, issues=["missing"]))
        self.assertEqual(md.device_bindings([], plan, scanning=True)[0]["issues"], ["scanning"])

    def test_confirmed_writer_participates_in_shared_device_detection_while_log_is_stale(self):
        runs = [self.run_info("a", "GPU 4"), self.run_info("b", "GPU 4", status="stale")]
        runs[1]["running"] = True
        results = md.device_bindings(runs, {"b": "4"})
        self.assertEqual([item["issues"] for item in results], [["shared"], ["stale", "shared"]])

    def test_numeric_plan_reports_log_health_without_false_verification(self):
        runs = [self.run_info("ok", "GPU 7"), self.run_info("cpu", logical="cpu", status="stale"),
                self.run_info("error", status="error"), self.run_info("waiting", self.uuid, status="waiting"),
                self.run_info("override", "GPU 6", mapped=True, label="GPU 7"),
                self.run_info("logical", logical="cuda:0", mapped=True, label="GPU 7")]
        results = md.device_bindings(runs, {r["name"]: "7" for r in runs})
        self.assertTrue(all(r["verified"] is None for r in results))
        self.assertEqual([r["issues"] for r in results], [
            [], ["mismatch", "stale"], ["index_unknown", "error"], ["index_unknown", "waiting"],
            ["mismatch", "label_conflict"], ["index_unknown"]
        ])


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
                         dict(label="GPU 7", host=runtime["host"], pid=os.getpid(), inferred=False,
                              logical="cuda:1", recorded="GPU 7", visible="4,7", uuid=runtime["gpu_uuid"]))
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

    def test_invalid_or_partial_metadata_is_not_a_physical_mapping(self):
        for bad in ("</script>", ["6"], 4, {}, "GPU----", "7,invalid"):
            runtime = dict(cuda_visible_devices=bad, physical_device_hint=bad, gpu_uuid=bad)
            device = md.device_for_run(dict(device="cuda:0", runtime=runtime), Path("."))
            self.assertEqual(device["logical"], "cuda:0")
            self.assertEqual(device["label"], "cuda:0")
            for field in ("recorded", "visible", "uuid"):
                self.assertIsNone(device[field])
        # A UUID prefix may select a device but is not a full UUID for identity comparisons.
        runtime = dict(cuda_visible_devices="GPU-abcd, 7", gpu_uuid="GPU-abcd", physical_device_hint="GPU-abcd")
        device = md.device_for_run(dict(device="cuda:0", runtime=runtime), Path("."))
        self.assertEqual((device["visible"], device["recorded"], device["uuid"]), ("GPU-abcd,7", "GPU-abcd", None))
        runtime = dict(physical_device_hint="invalid", gpu_uuid="MIG-12345678-1234-abcd-abcd-123456789abc")
        device = md.device_for_run(dict(device="cuda:0", runtime=runtime), Path("."))
        self.assertEqual(device["recorded"], runtime["gpu_uuid"])
        self.assertEqual(device["uuid"], runtime["gpu_uuid"])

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
                self.assertIsNone(md.local_writer(run, object()))
                (fds / "5").symlink_to(lock)
                self.assertEqual(md.local_writer(run, object()), 42)
                self.assertEqual(inspect()["label"], "cuda:0")
                (fds / "3").symlink_to(run / "metrics.jsonl")
                self.assertEqual(inspect(), dict(label="GPU 7", host=md.socket.gethostname(),
                                                 pid=42, inferred=True, logical="cuda:0", recorded="GPU 7",
                                                 visible=None, uuid=None))
                (fds / "4").symlink_to("/dev/nvidia5")
                self.assertEqual(inspect()["label"], "cuda:0")
