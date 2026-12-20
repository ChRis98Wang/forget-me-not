"""Check Lab launcher arguments and post-run validation without needing a GPU."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import depth, runner


ROOT = Path(__file__).resolve().parents[2]


class LabSmoke(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copy(ROOT / "t1.sh", self.root)
        # Capture the commands at the host probe and isolated Python boundaries.
        host = self.root / "python3"
        host.write_text('#!/bin/sh\nprintf "%s\\n" "$@" >> "$TMPDIR/host"\n')
        host.chmod(0o755)
        lab = self.root / ".venv-t1-lab31/bin/python"
        lab.parent.mkdir(parents=True)
        lab.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > "$TMPDIR/argv"\n')
        lab.chmod(0o755)

    def launch(self, *args):
        env = dict(os.environ, PATH=f"{self.root}:{os.environ['PATH']}", TMPDIR=str(self.root))
        (self.root / "host").write_text("")
        subprocess.run(["bash", "t1.sh", "lab", *args], cwd=self.root, env=env,
                       capture_output=True, check=True)
        argv = (self.root / "argv").read_text().splitlines()
        self.assertEqual(argv[2], "server")
        a = runner.parser(True).parse_args(argv[3:])
        self.assertEqual((a.device, a.engine), ("cuda", "isaaclab"))
        with patch.object(runner, "resolve_device", return_value="cuda:0"):
            start, end, cfg, course = runner.configure(a, {}, True)
        self.assertEqual((start, course.level, a.lab_tof, cfg["vision_dr"], cfg["dr_preset"]),
                         (0, 0, "enhanced", "v25", "deploy"))
        calls = (self.root / "host").read_text().splitlines()
        self.assertEqual(calls[2], "probe")
        if args[0] == "smoke":
            self.assertEqual((a.num_envs, a.steps, end, a.fresh), (4, 16, 2, True))
            self.assertEqual(a.out.parent, self.root)
            task = args[1] if len(args) > 1 and not args[1].startswith("-") else "toys-velocity"
            self.assertEqual(calls[5:], ["check-smoke", task, str(a.out)])
        else:
            self.assertEqual((a.num_envs, a.steps, end), (1024, 64, 50000))
            self.assertEqual(len(calls), 3)
        return a, cfg

    def test_waypoint_probe_matches_fresh_training(self):
        for task in ("bridge", "toys"):
            with self.subTest(task=task):
                probe, cfg = self.launch("smoke", task, "--out", "runs/existing", "--iterations", "999")
                self.assertTrue(probe.out.is_dir())
                self.assertEqual((cfg["terrain"], cfg["command_mode"]), (task, "waypoint"))
                formal, actual = self.launch(task, "--fresh")
                self.assertEqual(cfg, actual)
                self.assertEqual(formal.out, Path("runs") / f"t1_lab31_{task}")
                self.assertTrue(formal.fresh)
                self.assertIsNone(formal.init_from)

    def test_original_probe_and_graph_override(self):
        a, cfg = self.launch("smoke", "--no-lab-graph")
        self.assertFalse(a.lab_graph)
        self.assertEqual((cfg["terrain"], cfg["command_mode"]), ("toys", "velocity"))
        _, cfg = self.launch("smoke", "stairs-velocity")
        self.assertEqual((cfg["terrain"], cfg["command_mode"]), ("bridge", "velocity"))
        a, _ = self.launch("bridge", "--out", "runs/custom")
        self.assertEqual(a.out, Path("runs/custom"))

    def test_check_uses_training_config_and_both_metric_rows(self):
        for task in ("bridge", "toys"):
            a, cfg = self.launch("smoke", task)
            manifest = dict(vars(a), env=cfg, tof_sampling=depth.sampling_info(cfg["camera"]))
            (a.out / "config_0.json").write_text(json.dumps(manifest, default=str))
            rows = [dict(iteration=i, total_samples=i*64, loss=1., camera_frames=12,
                         numeric_reset=0, ppo_steps=1, waypoint_hits=0) for i in (1, 2)]
            if task == "toys":
                for row in rows:
                    row["toy_events"] = 0

            def check():
                (a.out / "metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
                return subprocess.run([sys.executable, "-I", str(ROOT / "tools/t1_lab31.py"),
                                       "check-smoke", task, str(a.out)], capture_output=True, text=True)

            self.assertNotEqual(check().returncode, 0)
            (a.out / "latest.pt").write_bytes(b"placeholder")
            result = check()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"PASS T1 Lab | {task} | waypoint", result.stdout)
            rows[0]["numeric_reset"] = 1
            self.assertNotEqual(check().returncode, 0)
            rows[0]["numeric_reset"] = 0
            del rows[-1]["toy_events" if task == "toys" else "waypoint_hits"]
            self.assertNotEqual(check().returncode, 0)
