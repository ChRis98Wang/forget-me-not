"""Independent A/B launches must see the same pinned Trot student and teacher."""
import json
from pathlib import Path
import shlex
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from . import distill, distill_plan
from .distill_policy import FORMAT, JointStudent


class PlanForkTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.a, self.b = root / "control A", root / "plan B"
        self.run = root / "student"
        self.run.mkdir()
        self.teacher = self.run / "frozen_teacher.pt"
        self.teacher.write_bytes(b"fixed")
        self.robot = root / "assets/t1.xml"
        self.robot.parent.mkdir()
        self.robot.write_bytes(b"robot")
        self.mesh = root / "T1 links"
        self.mesh.mkdir()
        for leg in ("FL", "FR", "RL", "RR"):
            for part in ("HIP_ROLL", "HIP_PITCH", "KNEE", "FOOT"):
                (self.mesh / f"{leg}_{part}_Link.STL").write_bytes(b"link")
        settings = SimpleNamespace(sync_read=True, robot_mesh_dir=self.mesh)
        cfg = dict(num_envs=2048, steps=128, seed=31517, layout_iters=25, teacher_only_iters=63,
                   anneal_iters=312, vision_dr="v25", task=distill.TASK, preset=distill.SYNC_PRESET,
                   teacher_sha256=distill.digest(self.teacher), robot_sha256=distill.digest(self.robot),
                   sync_read=True, vision_geometry=distill._vision_geometry(settings), lr=.0001,
                   teacher_speed=1., gait="trot-precision", foothold_weight=.01, risk_weight=.05,
                   terrain_weight=.02, demo_fraction=.125, profile="small", contact_cone="elliptic")
        m = JointStudent(sync_read=True)
        optimizer, heads = distill._training_modules(m, SimpleNamespace(**cfg, device="cpu"),
                                                     SimpleNamespace(risk_mix=1.))
        ck = dict(config=cfg, student=m.state_dict(), profile="small", format=FORMAT, frequency=3.2,
                  iteration=2276, optimizer=optimizer.state_dict(), auxiliary=heads.state_dict(),
                  course=dict(episodes=382, streak=1), steps_collected=40000)
        self.original = self.run / "latest.pt"
        torch.save(ck, self.original)
        resume = shlex.join(["--robot-mesh-dir", str(self.mesh), "--no-teacher-graph", "--no-fused-tof"])
        (self.run / "sizing.json").write_text(json.dumps(dict(resume=resume, batch_envs=32)))
        self.argv = ["--toy-root", str(root), "--from-run", str(self.run), "--out", str(self.b)]
        self.pair = self.argv + ["--control-out", str(self.a)]

    def test_pair_from_one_snapshot_and_commands(self):
        digest = distill.digest(self.original)
        with patch.object(distill_plan.os, "execv") as execute:
            distill_plan.main(self.pair + ["--prepare-only"])
            execute.assert_not_called()
        self.assertEqual(distill.digest(self.original), digest)
        self.assertEqual(distill.digest(self.a / "latest.pt"), digest)
        control, plan = [torch.load(path / "latest.pt", weights_only=True) for path in (self.a, self.b)]
        self.assertEqual(plan["config"], dict(control["config"], plan_action=True))
        self.assertEqual(plan["steps_collected"], control["steps_collected"])
        self.assertEqual(plan["course"], control["course"])
        for output in (self.a, self.b):
            record = json.loads((output / "plan_fork.json").read_text())
            self.assertEqual(record["source_sha256"], digest)
            args = distill.options(shlex.split(record["resume"])[3:])
            self.assertEqual(args.out, output)
            self.assertEqual(args.robot_mesh_dir, self.mesh)
            self.assertTrue(args.plateau_assist and args.precision_distill and args.fast_distill)
            self.assertFalse(args.teacher_graph or args.fused_tof)
            self.assertEqual((args.num_envs, args.steps, args.batch_envs), (2048, 128, 32))
            self.assertEqual(args.teacher[0].read_bytes(), b"fixed")

    def test_exec_only_plan_and_forward_overrides(self):
        with patch.object(distill_plan.os, "execv") as execute:
            distill_plan.main(self.pair + ["--teacher-graph", "--no-plateau-assist", "--batch-envs", "16"])
            execute.assert_called_once()
            args = distill.options(execute.call_args.args[1][3:])
            self.assertEqual(args.out, self.b)
            self.assertEqual(args.batch_envs, 16)
            self.assertTrue(args.teacher_graph)
            self.assertFalse(args.plateau_assist)

    def test_no_partial_pair_or_overwrites(self):
        with patch.object(distill, "save", side_effect=OSError("storage full")):
            with self.assertRaises(OSError):
                distill_plan.main(self.pair + ["--prepare-only"])
        self.assertFalse(self.a.exists() or self.b.exists())
        for dest in (self.b, self.run, self.run / "inside"):
            with self.assertRaises(SystemExit):
                distill_plan.main(self.argv + ["--control-out", str(dest), "--prepare-only"])
        self.b.mkdir()
        with self.assertRaises(SystemExit):
            distill_plan.main(self.pair + ["--prepare-only"])
        self.assertFalse(self.a.exists())

    def test_preflight_rejects_stale_or_incompatible_inputs(self):
        with self.assertRaisesRegex(ValueError, "until"):
            distill_plan.main(self.argv + ["--until", "2276", "--prepare-only"])
        for path, msg in ((self.mesh / "FL_FOOT_Link.STL", "geometry"), (self.robot, "Robot"),
                          (self.teacher, "teacher")):
            original = path.read_bytes()
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, msg):
                distill_plan.main(self.argv + ["--prepare-only"])
            self.assertFalse(self.b.exists())
            path.write_bytes(original)

    def test_conversion_preserves_adam_and_shares_one_live_predictor(self):
        ck = torch.load(self.original, map_location="cpu", weights_only=True)
        args = SimpleNamespace(**ck["config"], device="cpu")
        teacher = SimpleNamespace(risk_mix=1.)
        model = JointStudent.from_payload(ck)
        opt, heads = distill._training_modules(model, args, teacher, dict(ck))
        for param in (model.actor.module[-1].bias, heads.foothold[-1].bias):
            param.grad = torch.ones_like(param)
        opt.step()
        ck.update(student=model.state_dict(), auxiliary=heads.state_dict(), optimizer=opt.state_dict())
        rng = torch.random.get_rng_state()
        plan = distill.upgrade_plan_checkpoint(ck)
        self.assertTrue(torch.equal(rng, torch.random.get_rng_state()))
        torch.testing.assert_close(ck["optimizer"]["state"], plan["optimizer"]["state"])
        self.assertEqual(ck["optimizer"]["param_groups"], plan["optimizer"]["param_groups"][:-1])
        upgraded = JointStudent.from_payload(plan)
        optimizer, aux = distill._training_modules(upgraded, args, teacher, dict(plan))
        params = [p for group in optimizer.param_groups for p in group["params"]]
        self.assertEqual(len(params), len(set(params)))
        self.assertIs(aux.foothold, upgraded.plan_action.predictor)
        self.assertEqual(optimizer.state[aux.foothold[-1].bias]["step"].item(), 1)
        self.assertNotIn(upgraded.plan_action.mapper[-1].bias, optimizer.state)
        with self.assertRaises(ValueError):
            distill.upgrade_plan_checkpoint(plan)
        plan["auxiliary"]["foothold.2.bias"] = aux.foothold[-1].bias.detach() + .01
        with self.assertRaisesRegex(ValueError, "weights disagree"):
            JointStudent.from_payload(plan)

    def test_ablation_only_in_student_evaluation(self):
        common = ["--toy-root", ".", "--ablate-plan"]
        for mode in (["--teacher", "teacher"], ["--teacher", "teacher", "--eval-teacher"]):
            with self.assertRaises(SystemExit):
                distill.options(common + mode)
        self.assertTrue(distill.options(common + ["--eval-student", "student"]).ablate_plan)
