"""Keep exposure-aware precision Trot separate from the matched legacy control."""
from importlib.util import find_spec
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from . import distill


class SyncPresetTest(unittest.TestCase):
    base = ["--toy-root", ".", "--teacher", "trot.pt", "--device", "cpu"]
    sync = ["--preset", "trot-precision-sync"]

    def test_scene_renderer_and_optional_robot_assets_are_bound_to_the_student(self):
        args = SimpleNamespace(sync_read=True, robot_mesh_dir=None)
        self.assertEqual(distill._vision_geometry(args), dict(renderer="warp_toy_mesh"))
        with TemporaryDirectory() as directory:
            args.robot_mesh_dir = path = Path(directory)
            with self.assertRaises(FileNotFoundError):
                distill._vision_geometry(args)
            for leg in ("FL", "FR", "RL", "RR"):
                for part in ("HIP_ROLL", "HIP_PITCH", "KNEE", "FOOT"):
                    (path / f"{leg}_{part}_Link.STL").write_bytes(b"link")
            record = {"vision_geometry": distill._vision_geometry(args)}
            self.assertIn("robot_mesh_sha256", distill._vision_geometry(args, record))
            (path / "RL_FOOT_Link.STL").write_bytes(b"different")
            with self.assertRaisesRegex(ValueError, "geometry changed"):
                distill._vision_geometry(args, record)
            args.robot_mesh_dir = None
            with self.assertRaisesRegex(ValueError, "geometry changed"):
                distill._vision_geometry(args, record)

    def test_experiment_keeps_the_baseline_schedule(self):
        a = distill.options(self.base + ["--preset", "trot-precision"])
        b = distill.options(self.base + self.sync)
        self.assertNotEqual(a.out, b.out)
        self.assertEqual((a.contact_cone, b.contact_cone), ("pyramidal", "elliptic"))
        self.assertEqual({**vars(a), "out": b.out, "preset": b.preset, "contact_cone": b.contact_cone}, vars(b))
        teacher = SimpleNamespace(settings=dict(gait="cat-smooth"), fan_fov_deg=112,
                                  finish_lead_m=.15, toy_shapes="rich")
        with self.assertRaisesRegex(ValueError, "trot-precision"):
            distill._check_teacher(b, teacher)
        teacher.settings["gait"] = "trot-precision"
        distill._check_teacher(b, teacher)
        self.assertEqual((b.toy_shapes, b.fan_fov_deg, b.finish_lead_m), ("rich", 112, .15))
        with self.assertRaises(SystemExit):
            distill.options(self.base + self.sync + ["--toys", "80"])

    def test_reference_cones_match_even_with_unmarked_legacy_evaluations(self):
        from .distill_course import Course
        summary = dict(episodes=32, goals=30, gentle_goals=26, faults=0)
        report = dict(task="toys-distill", mode="teacher", dr="deploy", toys=24,
                      results=[dict(sha256="teacher", summary=summary)])
        legacy = Course.start(80)
        sync = Course.start(80, contact_cone="elliptic")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "evaluation.json"
            path.write_text(json.dumps(report))
            legacy.add_reference(path, "teacher")
            with self.assertRaisesRegex(ValueError, "contact cone"):
                sync.add_reference(path, "teacher")
            path.write_text(json.dumps(dict(report, contact_cone="elliptic")))
            sync.add_reference(path, "teacher")
            with self.assertRaisesRegex(ValueError, "contact cone"):
                legacy.add_reference(path, "teacher")

    def test_full_dr_requires_autonomous_v25_eval(self):
        base = ["--toy-root", ".", "--eval-full-dr"]
        for invalid in (["--teacher", "t"], ["--teacher", "t", "--smoke"],
                        ["--teacher", "t", "--eval-teacher"], ["--eval-student", "s", "--vision-dr", "off"]):
            with self.subTest(invalid=invalid), self.assertRaises(SystemExit):
                distill.options(base + invalid)
        args = distill.options(base + ["--eval-student", "s"])
        self.assertEqual(args.full_share, 1.)

    def test_full_dr_checks_live_physics_and_first_exposure(self):
        from .lab_tof import ActiveToF
        from .vision_dr import V25_RAMP_STEPS

        env = SimpleNamespace(legs=SimpleNamespace(dynamics=SimpleNamespace(intensity=torch.ones(2))))
        camera = SimpleNamespace(visual=ActiveToF(2, 5, "cpu"))
        visual = camera.visual
        visual.episodes.light_probability = 0.
        visual.reset([True, True], V25_RAMP_STEPS)
        stream = SimpleNamespace(evaluate=lambda check_camera: check_camera(camera))
        with self.assertRaisesRegex(RuntimeError, "V25"):
            distill._evaluate_full_dr(stream, env, 2)  # no exposure yet
        visual.capture(torch.ones(2, 42, 72))
        distill._evaluate_full_dr(stream, env, 2)
        visual.params["strength"][1] = .5
        with self.assertRaisesRegex(RuntimeError, "V25"):
            distill._evaluate_full_dr(stream, env, 2)
        env.legs.dynamics.intensity[0] = .2
        with self.assertRaisesRegex(RuntimeError, "physics"):
            distill._evaluate_full_dr(stream, env, 2)

    @unittest.skipUnless(find_spec("t1"), "Requires the Toy Lab checkout for gait settings")
    def test_sync_read_survives_resume_eval_and_ppo_transfer(self):
        """Run the real CLI training/checkpoint code with a stub scene and no GPU."""
        from .distill_policy import JointController, JointStudent
        from .distill_rollout import report

        teacher = SimpleNamespace(settings=dict(gait="trot-precision", speed=1., duty=.6),
                                  fan_fov_deg=112, finish_lead_m=.15, toy_shapes="rich",
                                  toys=64, frequency=3.2, sha256="teacher", iteration=14247,
                                  adaptive_speed=True, risk_mix=1.)
        env = Mock(max_episode_length=1100, step_dt=.02)
        env.sim.replays = 0
        env.fault_stats.return_value = {}
        env.legs = JointStudent()
        totals = torch.tensor([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        stream = Mock()
        stream.return_value.demo_count = 0
        stream.return_value.evaluate.return_value = totals
        stream.return_value.collect.side_effect = lambda *a: (
            None, None, dict(report(totals), teacher_fraction=0., teacher_only={}, domain={}))
        # Mock only the scene module. Restoring all sys.modules would undo
        # PyTorch's lazy imports without undoing their operator registrations.
        name = "forget_me_not.t1.distill_env"
        if name in sys.modules:
            self.addCleanup(sys.modules.__setitem__, name, sys.modules[name])
        else:
            self.addCleanup(sys.modules.pop, name, None)
        scene = Mock(return_value=env)
        sys.modules[name] = SimpleNamespace(scene=scene)
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]), \
                patch("forget_me_not.t1.distill_rollout.Stream", stream), \
                patch.object(distill, "_close"), \
                patch("forget_me_not.t1.distill_teacher.load_teacher", return_value=teacher), \
                patch("forget_me_not.t1.distill_loss.update_student", return_value={"student_updates": 1}):
            root = Path(tmp)
            (root / "assets").mkdir()
            (root / "assets/t1.xml").write_text("test")
            frozen = root / "teacher.pt"
            frozen.touch()
            teacher.sha256 = distill.digest(frozen)
            flags = ["--toy-root", tmp, "--device", "cpu", "--no-tensorboard", "--num-envs", "1"]
            train = flags + ["--teacher", str(frozen), "--profile", "small"]
            run, ppo, init = root / "sync", root / "ppo", root / "init"
            run.mkdir()
            ppo.mkdir()
            init.mkdir()
            distill.train(distill.options(train + self.sync + ["--out", str(run), "--until", "1"]), root)
            calibration = json.loads((run / "calibration/toys-4/evaluation.json").read_text())
            self.assertEqual((calibration["mode"], calibration["contact_cone"]), ("teacher", "elliptic"))
            resume = flags + ["--resume", str(run / "latest.pt"), "--until", "2"]
            with self.assertRaisesRegex(ValueError, "preset"):
                distill.train(distill.options(resume + ["--preset", "trot-precision"]), root)
            distill.train(distill.options(resume + self.sync), root)
            student = run / "student.pt"
            self.assertTrue(JointController.from_checkpoint(student).policy.sync_read)
            evaluate = flags + ["--eval-student", str(student), "--layouts", "1", "--out", tmp]
            result = distill.evaluate(distill.options(evaluate))
            self.assertTrue(result["sync_read"])
            self.assertEqual(result["contact_cone"], "elliptic")
            self.assertEqual(result["preset"], "trot-precision-sync")
            self.assertFalse(result["eval_full_dr"])
            self.assertEqual((result["physics_full_probability"], result["vision_heavy_probability"]), (.75, .70))
            env.legs.dynamics = SimpleNamespace(intensity=torch.ones(1))
            camera = SimpleNamespace(visual=SimpleNamespace(enhanced=True, steps=torch.ones(1),
                                                            params={"strength": torch.ones(1)}))
            def full_eval(check_camera):
                check_camera(camera)
                return totals
            stream.return_value.evaluate.side_effect = full_eval
            full = distill.evaluate(distill.options(evaluate + ["--eval-full-dr"]))
            self.assertTrue(full["eval_full_dr"])
            self.assertEqual((full["physics_full_probability"], full["vision_heavy_probability"]), (1., 1.))
            self.assertEqual(stream.call_args.kwargs["heavy_probability"], 1.)
            distill.train(distill.options(flags + ["--ppo-from", str(student), "--out", str(ppo), "--until", "1"]), root)
            distill.train(distill.options(flags + ["--init-student", str(student), "--out", str(init), "--until", "1"]), root)
            for call in scene.call_args_list:
                self.assertEqual(call.args[0].contact_cone, "elliptic")
            for directory, phase in ((run, "distill"), (ppo, "ppo"), (init, "distill")):
                row = json.loads((directory / "metrics.jsonl").read_text().splitlines()[-1])
                self.assertEqual((row["sync_read"], row["student_phase"]), (True, phase))
                self.assertEqual(row["contact_cone"], "elliptic")
                loaded, ck = distill.read_student(directory / "latest.pt")
                self.assertTrue(loaded.sync_read and ck["config"]["sync_read"])
                self.assertEqual(ck["config"]["contact_cone"], "elliptic")
                self.assertEqual(ck["course"]["contact_cone"], "elliptic")
