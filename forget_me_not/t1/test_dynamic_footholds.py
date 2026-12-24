"""V7 physical query frame, coherent memory, onset warnings and PPO replay."""
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch

from . import collision_risk as risk, foothold_memory as fm, gait, precision_walk as walk, runner, train
from .dynamic_footholds import query_geometry, wheel_tracks
from .packed import _frame_schedule, packed_replay
from .risk_metrics import dynamic_diagnostics
from .test_foothold_memory import policy
from .test_precision_integration import _solver


class DynamicFootholds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_measured_wheel_axis_with_tilt_and_free_spin(self):
        model = mujoco.MjModel.from_xml_path(str(gait.MJCF))
        self.assertEqual(model.nu, 12)
        d = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, d, 0)
        d.qpos[3:7] = np.array([.91, .1, -.23, .16]) / np.linalg.norm([.91, .1, -.23, .16])
        q = gait.HOME + np.linspace(-.18, .15, 12)
        for joint, angle in zip(gait.MOTORS, q):
            d.joint(joint + "_Joint").qpos[0] = angle
        for leg, spin in zip(("RL", "RR"), (1.1, -2.7)):
            wheel = d.joint(leg + "_FOOT_Joint")
            wheel.qpos[0] = spin
            self.assertAlmostEqual(model.dof_damping[model.jnt_dofadr[wheel.id]], .5)
        mujoco.mj_forward(model, d)
        rot = d.body("BASELINK").xmat.reshape(3, 3)
        yaw = np.arctan2(rot[1, 0], rot[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        expected = (np.array([d.site("sole_" + leg).xpos[:2] for leg in ("RL", "RR")])
                    - d.qpos[:2]) @ np.array([[c, -s], [s, c]])
        p = gait.proprio(np.zeros(3), -rot[2], q, np.zeros(12), np.zeros(12), gait.GaitState())
        centres, path = query_geometry(torch.tensor(p[None]).float().expand(2, -1),
                                       torch.tensor([[.2, .1, .3], [-.2, -.1, -.3]]))
        torch.testing.assert_close(path[:, :, 0], torch.tensor(expected).float().expand(2, -1, -1))
        self.assertTrue((centres[1, :2, 0] < centres[0, :2, 0]).all())
        tracks = wheel_tracks(path)
        torch.testing.assert_close(tracks[:, :, 3], path)
        torch.testing.assert_close(tracks[:, :, :, 0], path[:, :, None, 0].expand(-1, -1, 7, -1))
        torch.testing.assert_close(tracks[:, :, -1, -1, 1], path[:, :, -1, 1] + .06)

    @unittest.skipUnless(find_spec("warp"), "requires Warp")
    def test_audit_scores_same_trajectory_without_changing_actions(self):
        from .inference import T1Controller
        from .precision_eval import trial, summarize
        for version in (5, 6, 7):
            m = policy()
            if version >= 6:
                m.enable_collision_probability(dynamic_footholds=version == 7)
            ctrl = T1Controller(m, precision_walk=True, adaptive_speed=True, waypoint_forward_cap=.22)
            args = (ctrl, 2027, 1, "deploy", 0., .23)
            plain = trial(*args, localization="uwb")
            audited = trial(*args, localization="uwb", audit_footholds=True)
            pooled = summarize([audited, audited])["foothold_audit"]
            raw = audited.pop("foothold_audit")
            self.assertEqual(audited, plain)
            self.assertGreater(pooled["outbound"]["rear_samples"], 0)
            self.assertEqual(pooled["outbound"]["rear_samples"], 2*raw["outbound"]["rear"])
            self.assertIsNone(pooled["return"]["rear_path_coverage"])

    def test_risk_reprojection_uses_original_frame_grid(self):
        m = policy()
        m.enable_collision_probability(dynamic_footholds=True)
        bank = m.patch_bank(m.initial(3))
        rows = torch.tensor([2, 0])
        anchors, offsets, channels = fm.candidates("cpu")
        old = anchors[None] + torch.tensor([[[.08, 0.]], [[-.08, .03]]])
        p = torch.rand(2, 196, 2).sort(-1).values
        swept = torch.rand(2, 2, 7)
        captured = risk.store(fm.encode(torch.ones(2, 2, 12, 24)), p, torch.ones(2, 196),
                              torch.zeros(2, 4), old, swept)
        bank[rows, 160] = captured
        promote = torch.zeros(2, 160, dtype=torch.bool)
        promote[:, 18] = True
        fm.advance(bank, rows, 160, promote, torch.zeros_like(captured))
        torch.testing.assert_close(bank[rows, 18, -23:-9], swept.flatten(1))
        torch.testing.assert_close(bank[rows, 18, -9:-1], old.flatten(1))
        current = old.clone()
        current[0, :, 1] += .02
        current[1, 2:, 0] += .20
        tags = torch.zeros(2, 3, 200)
        valid = torch.zeros(2, 200, dtype=torch.bool)
        valid[:, 18] = True
        result = risk.recall(bank, rows, tags, valid, torch.ones(2, 200),
                             (current, offsets, channels)).view(2, 4, 7, 7, 2)
        p = p.view_as(result)
        torch.testing.assert_close(result[0, :, :, :-1], p[0, :, :, 1:], rtol=0., atol=.002)
        torch.testing.assert_close(result[1, :2], p[1, :2], rtol=0., atol=.002)
        self.assertTrue((result[0, :, :, -1] == -1).all() and (result[1, 2:] == -1).all())

    @unittest.skipUnless(find_spec("warp"), "requires Warp")
    def test_swept_gap_between_samples_across_periodic_seam(self):
        import warp as wp
        from .precision_heights import dynamic_clearance
        from .precision_terrain import CELLS, PARTS, PERIOD
        wp.init()
        task = SimpleNamespace()
        walk.init(task, "cpu", 1)
        boxes = torch.zeros(3, CELLS**2, PARTS, 5)
        boxes[2, 0, 0] = torch.tensor([.04, .15, .01, .01, .04])
        pose = torch.tensor([[PERIOD, .15, 0., 0.], [0., .15, 0., 0.]])
        path = torch.zeros(2, 2, 5, 2)
        path[..., 0] = torch.tensor([-.10, .18, .21, .24, .27])
        path[:, 1, :, 1] = -.20
        centres = task.anchors.repeat(2, 1, 1)
        centres[:, 0] = torch.tensor([.04, 0.])
        labels, sweep = dynamic_clearance(task, pose, boxes, torch.tensor([2, 0]),
                                          centres, path, torch.zeros(2))
        self.assertLess(sweep[0, 3], 0.)
        self.assertTrue((sweep[0, 7:] == .06).all() and (sweep[1] == .06).all())
        self.assertAlmostEqual(float(labels[0, 24]), -.032, places=5)
        self.assertTrue((labels[1] == .06).all())

    def test_first_warning_excludes_contact_in_progress_or_next_goal(self):
        flags = torch.zeros(10, 6, dtype=torch.bool)
        first = torch.zeros(10, 6, 4, dtype=torch.bool)
        first[[4, 5, 9, 6, 7, 5], range(6), 2] = True
        b = dict(done=flags, segment_done=flags.clone(), numeric_reset=flags.clone(), fresh=flags.clone(),
                 query_actual_xy=torch.zeros(10, 6, 4, 2), query_support=torch.ones_like(first),
                 query_return=flags, pose=torch.zeros(10, 6, 4), track_frames=torch.zeros(1, 6, 98),
                 sweep_clearance=torch.ones(10, 6, 14), sweep_frames=torch.zeros(1, 6, 14),
                 first_limb_touch=first, contact_frames=torch.ones(1, 6, 4))
        b["segment_done"][5, 3] = True
        b["numeric_reset"][7, 4] = True
        b["segment_done"][9, 2] = True
        b["fresh"][0] = True
        b["contact_frames"][0, 5, 2] = .49
        b["sweep_frames"][0, 0, 0] = torch.nan
        stats = dynamic_diagnostics(b, _frame_schedule(b, 1), torch.ones(4, 2))
        self.assertEqual(int(stats["first_warning_events"]), 3)
        self.assertEqual(int(stats["first_warning_hits"]), 2)
        self.assertEqual(int(stats["wheel_sweep_invalid"]), 1)
        self.assertEqual(int(stats["wheel_sweep_candidates"]), 83)
        self.assertEqual(int(stats["grid_out_front_fixed"]), 0)
        self.assertEqual(int(stats["grid_out_front_hits"]), (5*4 + 2 + 3)*2)
        self.assertEqual(int(stats["grid_wheel_path_hits"]), int(stats["grid_out_rear_samples"]))

    @unittest.skipUnless(find_spec("warp"), "requires Warp")
    def test_asynchronous_replay_without_privileged_input(self):
        m = policy()
        m.enable_collision_probability(dynamic_footholds=True)
        args = runner.parser(True).parse_args(["--device", "cpu", "--precision-walk-v7", "--fresh",
                                               "--num-envs", "3", "--profile", "small"])
        _, _, cfg, course = runner.configure(args, {}, True)
        with _solver():
            stream = train.Stream.start(m, 3, cfg, 42, course=course, engine="isaaclab", lab_graph=False)
            self.addCleanup(stream.envs.close)
            stream.envs.state["remaining"][:2] = torch.tensor([.035, .095])
            initial, b = train.collect(m, stream, 13, compact=True)
        schedule = _frame_schedule(b, len(b["track_frames"]))
        self.assertTrue((~schedule.valid).any())
        frames = b["track_frames"].transpose(0, 1)
        recorded = b["query_geometry"][schedule.frame_t, schedule.rows]
        torch.testing.assert_close(frames[..., :28][schedule.valid], recorded[schedule.valid])
        recorded = b["sweep_frames"].transpose(0, 1)[schedule.valid]
        for k in ("query_geometry", "clearance", "sweep_clearance", "sweep_frames", "pose", "query_actual_xy"):
            b[k] = torch.full_like(b[k], torch.nan)
        result = packed_replay(m, initial, b)
        logits = result["motion_logits"][..., 4:]
        torch.testing.assert_close(logits.sigmoid()[schedule.valid], recorded)
        logp = train._distribution(m, result["mean"]).log_prob(b["raw"]).sum(-1)
        torch.testing.assert_close(logp, b["old_logp"], rtol=1.e-5, atol=1.e-5)
        result["mean"].square().sum().backward(retain_graph=True)
        self.assertGreater(m.risk_embedding[0].weight.grad[:, -14:].abs().sum(), 0.)
        self.assertTrue(all(p.grad is None for p in m.risk_head.parameters()))
        risk.contact_loss(logits, schedule.valid, torch.ones_like(logits, dtype=torch.bool)).backward()
        self.assertGreater(m.risk_head.sweep[-1].weight.grad.abs().sum(), 0.)
