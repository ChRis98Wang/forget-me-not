"""Numerical and task contracts that do not require Isaac Lab or a GPU."""
import math
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np
import torch

from . import gait, lab_task, precision_terrain as terrain, precision_walk as walk, runner, waypoint
from .curriculum import EpisodeTracker
from .env import T1Env
from .test_lab_task import data_from


def config(*flags):
    args = runner.parser(True).parse_args(["--device", "cpu", "--precision-walk", *flags])
    _, _, cfg, course = runner.configure(args, {}, True)
    return args, cfg, course


class WalkTests(unittest.TestCase):
    def test_presets(self):
        args, cfg, course = config()
        self.assertEqual((args.engine, args.profile, args.num_envs, args.steps), ("isaaclab", "paper", 512, 64))
        self.assertTrue(args.fmn_toys and args.lab_fused_tof)
        self.assertEqual((args.dr_preset, args.vision_dr, args.lab_tof), ("deploy", "v25", "enhanced"))
        self.assertEqual((course.min_level, course.max_level, course.level), (4, 9, 4))
        self.assertNotIn("toy_corridor", cfg)
        tracker = EpisodeTracker(1, cfg, course)
        for level, (count, cap) in terrain.LEVELS.items():
            row = tracker.metrics()
            self.assertEqual((row["level"], row["toy_count"], row["speed_cap_mps"]), (level, count, cap))
            for _ in range(2):
                course.record(3000, 1950)
            self.assertEqual(course.level, min(9, level+1))
        for invalid in (["--start-level", "3"], ["--start-level", "10"], ["--engine", "mjx-warp"],
                        ["--no-adaptive-speed"], ["--direct-velocity"], ["--toy-corridor"]):
            with self.assertRaises(ValueError):
                config(*invalid)

    def test_field_and_cooldown_follow_periodic_cells(self):
        f = terrain.Field(2, "cpu", 81)
        ids = torch.arange(2)
        f.reset(ids, 9)
        s = dict(layout=torch.zeros(2, terrain.SLOTS, 5), toy_object=torch.zeros(2, terrain.SLOTS, dtype=torch.int32),
                 cooldown=torch.ones(2, terrain.SLOTS, dtype=torch.int32))
        f.refresh(s, np.arange(2), np.array([[.1, .1], [.1, .1]]), ids, reset=True)
        original = s["layout"].clone()
        owners = s["toy_object"].clone()
        self.assertTrue((owners >= 0).all() and (owners < terrain.SLOTS).all())
        self.assertTrue((original[..., 2:4] > 0.).all())
        self.assertTrue((original[..., 2:4] <= .049).all())
        f.refresh(s, [0], np.array([[.7, .1]]), ids[:1])
        common = s["cooldown"][0].bool()
        self.assertEqual(common.sum(), 6*terrain.PARTS)
        torch.testing.assert_close(s["layout"][0, common], original[0, common])
        torch.testing.assert_close(s["layout"][1], original[1])
        f.refresh(s, [0], np.array([[.1-terrain.PERIOD, .1+terrain.PERIOD]]), ids[:1])
        live = original[0, :, 4] > 0
        shifted = s["layout"][0, live].clone()
        shifted[:, :2] += torch.tensor([terrain.PERIOD, -terrain.PERIOD])
        torch.testing.assert_close(shifted, original[0, live])
        torch.testing.assert_close(s["toy_object"], owners)
        self.assertFalse(s["cooldown"][0].any())

    def test_targets_and_candidate_geometry(self):
        task = SimpleNamespace(speed=.20)
        walk.init(task, "cpu", 1)
        goal, angle, length, seconds, blind = walk.goals(task, torch.zeros(1000, 2), torch.zeros(1000), .35)
        self.assertTrue((goal[:, 0] < 0).any() and (goal[:, 0] > 0).any())
        self.assertTrue((angle.abs() > 2.).any())
        self.assertTrue(((length/(seconds-2.)) <= .35001).all())
        self.assertTrue(.38 < blind.float().mean() < .7)
        boxes = torch.tensor([[[x, .166, .025, .029, .046]] for x in [.18, .12]])
        labels = walk.labels(task, torch.zeros(2, 3), torch.zeros(2), boxes, torch.arange(2))
        self.assertEqual(labels.shape, (2, 196))
        self.assertLess(labels[0, 24], 0.)
        self.assertAlmostEqual(float(labels[1, 24]), .013, places=5)
        self.assertTrue((labels.abs() <= .06).all())

    def test_omni_reference_and_slew_match_deployment(self):
        _, cfg, _ = config()
        e = T1Env()
        e.reset()
        task = lab_task.Task(e.model, cfg, "cpu")
        state = gait.GaitState()
        s = dict(phase=torch.zeros(1), speed=torch.zeros(1), twist=torch.zeros(1, 3))
        for vector in ([1., 0., 0.], [-1., 0., 0.], [0., .5, 1.], [0., 0., -1.], [0., 0., 0.]):
            for tick in range(40):
                cmd = torch.tensor([vector])
                s["walk_cmd"] = gait.walk_blend(task.xp, s["twist"], cmd)
                self.assertLessEqual(float((s["walk_cmd"]-s["twist"])[0,:2].norm()), .04001)
                ctrl, phase, speed, stance, lift = task.targets(s, torch.zeros(1, 12))
                s.update(phase=phase, speed=speed, twist=s["walk_cmd"])
                state = gait.walk_advance(state, np.asarray(vector))
                ref = np.clip(gait.walk_reference(state, vector), *gait.LIMITS.T)
                np.testing.assert_allclose(ctrl[0], ref, atol=5e-5)
                self.assertTrue(torch.isfinite(lift).all())

    def test_nominal_flat_ground_in_all_octants(self):
        # Zero residual. No trained-policy performance is inferred from this test.
        for angle in np.arange(8)*math.pi/4.:
            e = T1Env(terrain="flat")
            e.reset()
            d, state = e.data, gait.GaitState()
            heading = np.array([np.cos(angle), np.sin(angle)])
            for i in range(180):
                r = d.xmat[e._base]
                yaw = np.arctan2(r[3], r[0])
                cmd = waypoint.encode(np, d.qpos[:2], yaw, 1.5*heading, 0., 9.5-i*.02)
                twist = waypoint.walk_velocity(np, cmd, .2, r[8], forward_cap=.35, previous=state.speed)
                state = gait.walk_advance(state, twist)
                d.ctrl[:] = np.clip(gait.walk_reference(state, twist), *gait.LIMITS.T)
                mujoco.mj_step(e.model, d, nstep=10)
                self.assertGreater(d.qpos[2], .205)
                self.assertGreater(r[8], .62)
            self.assertGreater(d.qpos[:2] @ heading, .35)
            if abs(heading[1]) > .99:
                self.assertLess(abs(d.qpos[0]), .09)

    def test_touchdown_debounce_and_dirty_segment(self):
        _, cfg, _ = config()
        e = T1Env()
        e.reset()
        task = lab_task.Task(e.model, cfg, "cpu")
        walk.init(task, "cpu", 4)
        data = data_from([e])
        z = torch.zeros(1)
        contacts = torch.ones(1, 4, dtype=torch.bool)
        zeros = torch.zeros(1, 12)
        xy = data.qpos[:, :2]
        s = dict(layout=torch.tensor([[[0., 0., .01, .01, -1.]]]),
                 walk_cmd=torch.tensor([[.2, 0., 0.]]), wp_command=torch.tensor([[1.,0.,0.,1.,6.]]),
                 goal=xy+torch.tensor([[1., 0.]]), goal_yaw=z, steps=z.int(), cap=z+.35, walk_level=z+4,
                 air=torch.full((1,2), 3), touched=torch.zeros(1,2,dtype=torch.bool),
                 toy_touch=torch.tensor([[True,False,True,False]]), rear_active=torch.zeros(1,2,dtype=torch.bool),
                 dirty=z.bool(), peak=z+2., events=z.int()+1, total=z.int(), worst=z, prev=zeros,
                 since_landing=torch.full((1,2),.1), clean_distance=z, initial_blind=z.bool(),
                 best=z+1., length=z+1., remaining=z+6.)
        def tick():
            return walk.finish(task, data, s, zeros, z, z, contacts, torch.zeros(1,4), contacts, xy, 4)
        s, m, _ = tick()
        self.assertEqual((m["front_landings"], m["front_unsafe"], m["rear_hits"]), (2, 1, 1))
        self.assertFalse(m["done"] or m["segment_done"])
        s, m, _ = tick()
        self.assertEqual((m["front_landings"], m["rear_hits"]), (0, 0))
        s.update(goal=xy.clone(), peak=z, events=z.int(), toy_touch=torch.zeros_like(contacts))
        s, m, _ = tick()
        self.assertTrue(m["segment_done"] and m["arrived"])
        self.assertFalse(m["success"] or m["done"] or s["dirty"])
        s.update(goal=xy.clone())
        s, m, _ = tick()
        self.assertTrue(m["success"])
        self.assertFalse(m["done"])
