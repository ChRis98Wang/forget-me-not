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
        self.enterContext(patch.dict(os.environ, T1_LAB31_VENV=""))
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
                         (0, 4 if a.fmn_toys and not a.precision_walk_v3 else 0, "v25" if a.fmn_toys and not a.precision_walk else "enhanced", "v25", "deploy"))
        calls = (self.root / "host").read_text().splitlines()
        self.assertEqual(calls[2], "probe")
        if args[0] == "smoke":
            self.assertEqual((a.num_envs, a.steps, end, a.fresh), (4, 16, 2, True))
            self.assertEqual(a.out.parent, self.root)
            task = args[1] if len(args) > 1 and not args[1].startswith("-") else "toys-velocity"
            self.assertEqual(calls[5:], ["check-smoke", task, str(a.out)])
        else:
            defaults = 256 if a.collision_probability else 512 if a.precision_walk else 1024
            self.assertEqual((a.num_envs, a.steps, end), (defaults, 64, 50000))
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

    def test_reuse_managed_lab_runtime(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("lab_cli", ROOT / "tools/t1_lab31.py")
        cli = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cli)
        shared = self.root / "other-runtime"
        (self.root / ".venv-t1-lab31").rename(shared)
        (shared / "pyvenv.cfg").touch()
        (shared / ".t1-lab31").write_text("experimental-580")
        with patch.dict(os.environ, T1_LAB31_VENV=str(shared), CUDA_VISIBLE_DEVICES="1"):
            self.launch("toys-fmn", "--fresh")
            with patch.object(cli.subprocess, "run") as call:
                cli.probe("experimental-580")
                self.assertEqual(call.call_args.args[0][0], str(shared / "bin/python"))
                (shared / ".t1-lab31").unlink()
                with self.assertRaisesRegex(ValueError, "managed Lab"):
                    cli.probe("experimental-580")

    def test_fmn_preset_and_smoke_match(self):
        a, cfg = self.launch("toys-fmn", "--fresh")
        probe, tiny = self.launch("smoke", "toys-fmn")
        self.assertEqual(cfg, tiny)
        self.assertTrue(a.fmn_toys and a.lab_fused_tof and a.tf32 and a.lab_graph)
        self.assertEqual((a.cuda_budget_gib, a.batch_envs, a.rollout_kv), (20, 64, True))
        self.assertEqual((a.epochs, a.minibatches, a.auto_batch_envs, a.level_floor), (4, 2, True, 4))
        self.assertEqual((a.command_mode, cfg["waypoint_forward_cap"]), ("waypoint", 1.))
        self.assertTrue(cfg["route_guard"] and a.adaptive_actor_lr)
        self.assertEqual(a.out.name, "t1_lab31_toys-fmn")
        self.assertEqual((probe.epochs, probe.minibatches), (1, 1))

    def test_precision_and_smoke_share_budget_and_reward(self):
        args, cfg = self.launch("precision-walk", "--fresh")
        tiny, short = self.launch("smoke", "precision-walk")
        self.assertEqual(cfg, short)
        self.assertTrue(cfg["walk_reward_v2"])
        self.assertEqual((tiny.cuda_budget_gib, args.cuda_budget_gib), (20, 20))
        self.assertTrue(args.rollout_kv and args.auto_batch_envs and args.lab_fused_tof)
        self.assertEqual((args.profile, args.num_envs, args.steps, args.epochs, args.minibatches),
                         ("paper", 512, 64, 4, 2))
        self.assertEqual(args.out.name, "t1_lab31_precision-walk")

    def test_precision_v2_isolated_output_and_budget(self):
        args, cfg = self.launch("precision-walk-v2", "--fresh")
        tiny, short = self.launch("smoke", "precision-walk-v2")
        self.assertEqual(cfg, short)
        self.assertTrue(args.precision_walk_v2 and cfg["walk_reward_v2"])
        self.assertEqual(args.out, Path("runs/t1_lab31_precision-walk-v2"))
        self.assertEqual((tiny.cuda_budget_gib, args.cuda_budget_gib), (20, 20))
        lower, _ = self.launch("precision-walk-v2", "--cuda-budget-gib", "16")
        self.assertEqual(lower.cuda_budget_gib, 16)
        for value in ("0", "24", "nan"):
            with self.assertRaisesRegex(ValueError, "cuda-budget-gib"):
                self.launch("precision-walk-v2", "--cuda-budget-gib", value)
        with self.assertRaisesRegex(ValueError, "V1 comparison"):
            self.launch("precision-walk-v2", "--no-walk-reward-v2")

    def test_v4_smoke_and_training_share_objective(self):
        args, cfg = self.launch("precision-walk-v4", "--fresh")
        tiny, short = self.launch("smoke", "precision-walk-v4")
        self.assertEqual(cfg, short)
        self.assertTrue(args.spatial_toys and cfg["walk_reward_v4"] and tiny.spatial_toys)
        self.assertEqual(args.out, Path("runs/t1_lab31_precision-walk-v4"))
        self.assertEqual((tiny.cuda_budget_gib, args.cuda_budget_gib), (20, 20))

    def test_v5_keeps_v4_task_with_isolated_output(self):
        args, cfg = self.launch("precision-walk-v5", "--fresh")
        tiny, short = self.launch("smoke", "precision-walk-v5")
        self.assertEqual(cfg, short)
        self.assertEqual(cfg, self.launch("precision-walk-v4", "--fresh")[1])
        self.assertTrue(args.foothold_memory and args.spatial_toys and tiny.foothold_memory)
        self.assertEqual(args.out, Path("runs/t1_lab31_precision-walk-v5"))
        self.assertEqual((tiny.cuda_budget_gib, args.cuda_budget_gib), (20, 20))

    def test_v6_fresh_from_l0_with_distinct_output(self):
        args, cfg = self.launch("precision-walk-v6", "--fresh")
        tiny, short = self.launch("smoke", "precision-walk-v6")
        self.assertEqual(cfg, short)
        self.assertEqual(cfg, self.launch("precision-walk-v5", "--fresh")[1])
        self.assertTrue(args.collision_probability and args.foothold_memory and tiny.collision_probability)
        self.assertTrue(args.fresh and args.spatial_toys and cfg["walk_reward_v4"])
        self.assertIsNone(args.init_from)
        self.assertIsNone(args.resume)
        self.assertEqual(args.out, Path("runs/t1_lab31_precision-walk-v6"))
        self.assertEqual((args.profile, args.num_envs, args.steps, args.epochs, args.minibatches),
                         ("paper", 256, 64, 4, 2))
        self.assertEqual((args.level_floor, tiny.cuda_budget_gib, args.cuda_budget_gib), (0, 20, 20))
        self.assertAlmostEqual(args.lr, .00003)

    def test_v7_launch_and_smoke_match(self):
        args, cfg = self.launch("precision-walk-v7", "--fresh")
        tiny, short = self.launch("smoke", "precision-walk-v7")
        self.assertEqual(cfg, short)
        self.assertTrue(args.dynamic_footholds and tiny.dynamic_footholds and cfg["walk_reward_v7"])
        self.assertTrue(args.collision_probability and args.foothold_memory and args.spatial_toys)
        self.assertEqual(args.out, Path("runs/t1_lab31_precision-walk-v7"))
        self.assertEqual((args.profile, args.num_envs, args.steps, args.epochs, args.minibatches),
                         ("paper", 256, 64, 4, 2))
        self.assertEqual((args.level_floor, tiny.cuda_budget_gib, args.cuda_budget_gib), (0, 20, 20))

    def test_v8_uses_v7_task_with_separate_warmup_run(self):
        args, cfg = self.launch("precision-walk-v8", "--fresh")
        tiny, short = self.launch("smoke", "precision-walk-v8")
        old, previous = self.launch("precision-walk-v7", "--fresh")
        self.assertEqual(cfg, short)
        self.assertEqual(cfg, previous)
        self.assertFalse(old.risk_warmup)
        self.assertTrue(args.risk_warmup and tiny.risk_warmup and args.dynamic_footholds)
        self.assertTrue(args.collision_probability and args.foothold_memory and args.spatial_toys)
        self.assertEqual(args.out, Path("runs/t1_lab31_precision-walk-v8"))
        self.assertEqual((args.profile, args.num_envs, args.steps, args.epochs, args.minibatches),
                         ("paper", 256, 64, 4, 2))
        self.assertEqual((args.level_floor, tiny.cuda_budget_gib, args.cuda_budget_gib), (0, 20, 20))

    def test_v8_version_guards(self):
        from .collision_risk import COLLISION_METADATA
        from .test_foothold_launch import configure

        v7, v8 = "--precision-walk-v7", "--precision-walk-v8"
        old = dict(training=dict(foothold_memory=True, dynamic_footholds=True, **COLLISION_METADATA),
                   env=dict(walk_reward_v7=True))
        new = dict(old, training=dict(old["training"], risk_warmup=True, risk_alpha=0.))
        with self.assertRaisesRegex(ValueError, "single"):
            configure(v7, v8)
        for flag, saved in ((v7, new), (v8, old)):
            with self.assertRaisesRegex(ValueError, "V8"):
                configure(flag, "--resume", "other.pt", saved=saved)
            with self.assertRaisesRegex(ValueError, "init-from"):
                configure(flag, "--init-from", "other.pt", saved=saved)
        args = runner.parser(True).parse_args([v8, "--out", str(self.root)])
        with self.assertRaisesRegex(ValueError, "fresh"):
            runner.run(args, server=True)

    def test_original_probe_and_graph_override(self):
        a, cfg = self.launch("smoke", "--no-lab-graph")
        self.assertFalse(a.lab_graph)
        self.assertEqual((cfg["terrain"], cfg["command_mode"]), ("toys", "velocity"))
        _, cfg = self.launch("smoke", "stairs-velocity")
        self.assertEqual((cfg["terrain"], cfg["command_mode"]), ("bridge", "velocity"))
        a, _ = self.launch("bridge", "--out", "runs/custom")
        self.assertEqual(a.out, Path("runs/custom"))

    def test_check_uses_training_config_and_both_metric_rows(self):
        for task in ("bridge", "toys", "toys-fmn", "precision-walk", "precision-walk-v2",
                     "precision-walk-v3", "precision-walk-v4", "precision-walk-v5", "precision-walk-v6",
                     "precision-walk-v7", "precision-walk-v8"):
            a, cfg = self.launch("smoke", task)
            manifest = dict(vars(a), env=cfg, tof_sampling=depth.sampling_info(cfg["camera"]))
            if a.fmn_toys:
                manifest.update(critic_memory_tag="true_step", toy_objective="footprint_v3")
            if a.precision_walk:
                manifest.update(toy_objective="omni_footprint_v2")
            if a.precision_walk_v3:
                manifest.update(toy_objective="omni_footprint_v3", waypoint_dr=dict(rate_hz=10))
            if a.spatial_toys:
                manifest.update(toy_objective="omni_footprint_v4", spatial_grid=[3, 9], aux_head_lr=.001)
            if a.collision_probability:
                manifest.update(risk_version=1, margin_threshold_m=.01, collision_threshold_m=0.,
                                collision_loss_weight=.2, contact_horizon_ticks=10,
                                contact_threshold_n=.5, contact_loss_weight=.1)
            if a.dynamic_footholds:
                manifest["toy_objective"] = "omni_footprint_v7"
            (a.out / "config_0.json").write_text(json.dumps(manifest, default=str))
            rows = [dict(iteration=i, total_samples=i*64, loss=1., camera_frames=12,
                         numeric_reset=0, ppo_steps=1, waypoint_hits=0) for i in (1, 2)]
            if cfg["terrain"] == "toys":
                for row in rows:
                    row["toy_events"] = 0
                    if a.fmn_toys:
                        row.update(toy_count=16, ppo_planned_steps=1, first_minibatch_kl=0.)
                    if a.precision_walk:
                        row.update(segments=0, goal_outside_fov_rate=.5, clearance_loss=.12,
                                   device_sample_max_mib=6144, effective_budget_mib=20480,
                                   device_peak_estimate_mib=7168)
                    if a.precision_walk_v3:
                        row.update(toy_count=2, uwb_age_ms=120., uwb_error_mm=30.,
                                   toy_clean_progress=.2, toy_occ_contrast=.7)
                    if a.spatial_toys:
                        row.update(tof_relief_active_rate=.1, aux_head_lr=.001, toy_adjustment=.03,
                                   toy_rush_cost=.01, toy_shuffle_cost=.02, practice_segments=0,
                                   return_segments=0)
                    if a.foothold_memory:
                        row.update(foothold_known_rate=0.)
                    if a.collision_probability:
                        row.update(collision_brier=.04, margin_brier=.05, collision_candidates=196*12,
                                   collision_invalid=0, contact200_candidates=32, contact200_invalid=0,
                                   contact200_brier=.08, contact200_loss=.2)
                    if a.risk_warmup:
                        row.update(risk_alpha=0., first200_invalid=0, first200_candidates=8,
                                   first200_brier=.03, first200_loss=.15,
                                   **{f"first200_bin{k}_n": 2 for k in range(4)})
                    if a.dynamic_footholds:
                        row.update(return_steps=0, return_dirty_arrivals=0, return_timeouts=0, return_falls=0,
                                   return_outside=0, wheel_sweep_loss=.1, wheel_sweep_brier=.02,
                                   wheel_sweep_queries=14*12)

            def check():
                (a.out / "metrics.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
                return subprocess.run([sys.executable, "-I", str(ROOT / "tools/t1_lab31.py"),
                                       "check-smoke", task, str(a.out)], capture_output=True, text=True)

            self.assertNotEqual(check().returncode, 0)
            (a.out / "latest.pt").write_bytes(b"placeholder")
            result = check()
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(f"PASS T1 Lab | {task} | waypoint", result.stdout)
            if a.risk_warmup:
                rows[1].pop("risk_alpha")
                self.assertNotEqual(check().returncode, 0)
                rows[1]["risk_alpha"] = 1.
                self.assertNotEqual(check().returncode, 0)
                rows[1]["risk_alpha"] = 0.
                rows[1]["risk_memory_known"] = 1
                self.assertNotEqual(check().returncode, 0)
                rows[1].pop("risk_memory_known")
                rows[1]["first200_bin2_n"] = 0
                self.assertNotEqual(check().returncode, 0)
                rows[1]["first200_bin2_n"] = 2
                (a.out / "config_0.json").write_text(json.dumps(dict(manifest, risk_warmup=False), default=str))
                self.assertNotEqual(check().returncode, 0)
                (a.out / "config_0.json").write_text(json.dumps(manifest, default=str))
            if a.dynamic_footholds:
                for key in ("return_steps", "wheel_sweep_queries", "wheel_sweep_brier", "wheel_sweep_loss"):
                    value = rows[1].pop(key)
                    self.assertNotEqual(check().returncode, 0)
                    rows[1][key] = value
                for wrong in (dict(dynamic_footholds=False), dict(env=dict(cfg, walk_reward_v7=False)),
                              dict(toy_objective="omni_footprint_v4")):
                    (a.out / "config_0.json").write_text(json.dumps(dict(manifest, **wrong), default=str))
                    self.assertNotEqual(check().returncode, 0)
                (a.out / "config_0.json").write_text(json.dumps(manifest, default=str))
            if a.collision_probability:
                rows[0].pop("collision_brier")
                self.assertNotEqual(check().returncode, 0)
                rows[0]["collision_brier"] = 1.1
                self.assertNotEqual(check().returncode, 0)
                rows[0]["collision_brier"] = .04
                rows[0]["collision_candidates"] -= 1
                self.assertNotEqual(check().returncode, 0)
                rows[0]["collision_candidates"] += 1
                rows[0]["contact200_candidates"] = 0
                self.assertNotEqual(check().returncode, 0)
                rows[0]["contact200_candidates"] = 32
                for wrong in (dict(fresh=False), dict(collision_probability=False), dict(margin_threshold_m=0.),
                              dict(contact_horizon_ticks=1)):
                    (a.out / "config_0.json").write_text(json.dumps(dict(manifest, **wrong), default=str))
                    self.assertNotEqual(check().returncode, 0)
                (a.out / "config_0.json").write_text(json.dumps(manifest, default=str))
            if a.foothold_memory:
                rows[1].pop("foothold_known_rate")
                self.assertNotEqual(check().returncode, 0)
                rows[1]["foothold_known_rate"] = .4
                (a.out / "config_0.json").write_text(json.dumps(dict(manifest, foothold_memory=False), default=str))
                self.assertNotEqual(check().returncode, 0)
                (a.out / "config_0.json").write_text(json.dumps(manifest, default=str))
            if a.spatial_toys:
                rows[1].pop("toy_adjustment")
                self.assertNotEqual(check().returncode, 0)
                rows[1]["toy_adjustment"] = .03
            if task == "precision-walk-v2":
                for value in (0, 24):
                    bad = dict(manifest, cuda_budget_gib=value)
                    (a.out / "config_0.json").write_text(json.dumps(bad, default=str))
                    self.assertNotEqual(check().returncode, 0)
                (a.out / "config_0.json").write_text(json.dumps(manifest, default=str))
            if a.precision_walk:
                rows[0]["device_sample_max_mib"] = 20481
                self.assertNotEqual(check().returncode, 0)
                rows[0]["device_sample_max_mib"] = 6144
            rows[0]["numeric_reset"] = 1
            self.assertNotEqual(check().returncode, 0)
            rows[0]["numeric_reset"] = 0
            del rows[-1]["toy_events" if task.startswith("toys") else "waypoint_hits"]
            self.assertNotEqual(check().returncode, 0)
