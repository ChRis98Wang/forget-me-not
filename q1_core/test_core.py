"""Run with Q1_MODEL pointing to the pinned external V3 XML."""
import os
from pathlib import Path
import tempfile
import unittest

import mujoco as mj
import numpy as np

from . import (ACTOR_SHAPES, Camera, DT, JOINTS, NOMINAL, Q1Env, SOLE_CENTER,
               SOLE_POINTS, action_target, validate_actor)
from .course import Terrain, shoelace, support_fraction
from .prepare import load_model
from .randomization import KD, KP

ZERO = np.zeros(22, dtype=np.float32)
MODEL = os.environ.get("Q1_MODEL")


class ContractTests(unittest.TestCase):
    def test_no_unverified_asset(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q1.xml"
            path.write_text("<mujoco/>")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load_model(path)

    def test_camera_calibration(self):
        camera = Camera(width=5, height=3, pitch=0., fx=5., fy=7.)
        rays = camera.rays()
        np.testing.assert_allclose(rays[1, 2], [1., 0., 0.])
        np.testing.assert_allclose(rays[2, 3], [1., -.2, -1/7])
        for options in (dict(width=-1), dict(height=0), dict(fx=np.nan), dict(near=2., far=1.)):
            with self.assertRaises(ValueError):
                Camera(**options)

    def test_sole_intersects_gap_despite_safe_corners(self):
        terrain = Terrain.sample(np.random.default_rng(0), 1)
        xy = (SOLE_POINTS - SOLE_CENTER)[:, :2] + [.340, .100]
        self.assertTrue((terrain.height(*xy.T) > -.1).all())
        self.assertAlmostEqual(support_fraction(terrain, xy, 0.), .783932, places=5)
        self.assertAlmostEqual(support_fraction(terrain, xy - [.20, 0.], 0.), 1.)
        self.assertTrue(.008 < shoelace(xy) < .009134)


@unittest.skipUnless(MODEL, "set Q1_MODEL to the external Q1 V3 XML for physics tests")
class PhysicsTests(unittest.TestCase):
    def make(self, task="long", dr=False, **options):
        options.setdefault("camera", Camera(width=48, height=32))
        return Q1Env(MODEL, task=task, dr=dr, **options)

    def test_reset_mapping_frequency_and_exposure(self):
        env = self.make(camera=Camera(), max_steps=7)
        obs, info = env.reset(seed=8, stand=False)
        self.assertEqual(tuple(env.model.joint(j).name for j in range(1, 23)), JOINTS)
        self.assertAlmostEqual(mj.mj_getTotalmass(env.model), 16.917288)
        self.assertEqual(info["critic"].shape, (12,))
        self.assertEqual(obs["depth"].shape, (190, 288))
        self.assertEqual(set(obs), set(ACTOR_SHAPES))
        self.assertTrue(all(x.dtype == np.float32 for x in obs.values()))
        np.testing.assert_allclose(obs["q"], NOMINAL)
        with self.assertRaises(ValueError):
            validate_actor({**obs, "terrain": np.zeros(2)})
        with self.assertRaises(ValueError):
            validate_actor({**obs, "q": np.zeros(12)})
        with self.assertRaises(ValueError):
            env.step(np.full(22, np.nan))
        for sign in (-1., 1.):
            target = action_target(np.full(22, 20 * sign))
            lo, hi = env.model.jnt_range[1:].T
            self.assertTrue(((target >= lo) & (target <= hi)).all())
        stamp = obs["depth"]
        for tick in range(1, 8):
            obs, reward, terminal, timeout, info = env.step(ZERO)
            self.assertAlmostEqual(env.data.time, tick * .02)
            self.assertAlmostEqual(float(obs["age"][0]), tick % 5 * DT)
            if tick < 5:
                np.testing.assert_array_equal(obs["depth"], stamp)
            self.assertTrue(np.isfinite(reward))
            self.assertFalse(terminal)
            self.assertEqual(timeout, tick == 7)
        with self.assertRaises(RuntimeError):
            env.step(ZERO)

    def test_randomization_is_physical_bounded_and_seeded(self):
        env = self.make(dr=True)
        delays = set()
        for seed in range(8):
            obs, _ = env.reset(seed=seed, stand=False)
            m, dyn = env.model, env.dynamics
            self.assertTrue(13.92 <= mj.mj_getTotalmass(m) <= 19.92)
            self.assertTrue(.3 <= dyn.friction <= 1.5)
            np.testing.assert_allclose(m.geom_friction[:, 0], dyn.friction)
            np.testing.assert_allclose(m.body_ipos[1] - dyn.com_shift, [.002043, -4e-6, .049044])
            self.assertTrue((np.abs(dyn.com_shift) <= [.008, .008, .005]).all())
            for ratios in (dyn.kp / KP, dyn.kd / KD):
                self.assertTrue(((ratios >= .8) & (ratios <= 1.2)).all())
            limits = dyn.limits / m.jnt_actfrcrange[1:, 1]
            self.assertTrue(((limits >= .75) & (limits <= 1.)).all())
            delays.add(tuple(dyn.delays.values()))
            other, _ = env.reset(seed=seed, stand=False)
            for k in obs:
                np.testing.assert_array_equal(other[k], obs[k])
            self.assertEqual(env.dynamics.mass, dyn.mass)
        self.assertGreater(len(delays), 1)
        self.assertTrue(any(len(set(ds)) > 1 for ds in delays))
        env.push_at = 0
        for tick in range(5):
            env.step(np.ones(22))
            self.assertTrue((np.abs(env.data.qfrc_applied[6:]) <= env.dynamics.limits).all())
            self.assertEqual(bool(env.data.xfrc_applied[1].any()), tick < 4)

    def test_layout_and_pushes_are_independent_of_camera_and_episode_length(self):
        small = self.make(dr=True, camera=Camera(24, 16))
        large = self.make(dr=True)
        for env in (small, large):
            env.reset(seed=23, stand=False)
            env.push_at = 6
        for _ in range(7):
            a = small.step(ZERO)[0]
            b = large.step(ZERO)[0]
            for name in set(a) - {"depth"}:
                np.testing.assert_array_equal(a[name], b[name])
        np.testing.assert_array_equal(small.push, large.push)
        self.assertGreater(np.linalg.norm(large.push), 0.)
        large.step(ZERO)
        for env in (small, large):
            env.reset(level=2)
        np.testing.assert_array_equal(small.terrain.boxes, large.terrain.boxes)
        self.assertEqual(small.dynamics.mass, large.dynamics.mass)

    def test_nominal_free_base_stand_with_double_support(self):
        env = self.make()
        obs, _ = env.reset(seed=3, stand=True)
        np.testing.assert_array_equal(obs["gait"], [0, 1, 1])
        for _ in range(150):
            _, _, terminal, _, info = env.step(ZERO)
            self.assertTrue(info["double_support"])
        self.assertTrue(terminal and info["settled"] and info["success"])
        self.assertTrue(info["heel"].all() and info["toe"].all())
        self.assertLess(info["slip"].max(), .005)
        self.assertLess(np.linalg.norm(env.pose[:2]), .02)

    def test_contact_is_measured_independently_of_clock(self):
        env = self.make()
        obs, info = env.reset(stand=False)
        for side in (0, 1):
            # Rotate only one real leg into flexion. The other foot supports the robot.
            d = env.data
            d.qpos[7:] = NOMINAL
            d.qpos[7 + 6*side:13 + 6*side] = [-.55, 0, 0, 1.1, -.55, 0]
            mj.mj_forward(env.model, d)
            env.feet.clear()
            env.feet.record(d, d.qvel)
            measured = env._info(env.pose)
            self.assertFalse(measured["contact"][side])
            self.assertTrue(measured["contact"][1-side])
            self.assertGreater(measured["toe_clearance"][side], .025)
            self.assertFalse(measured["double_support"])

    def test_stride_is_directional_and_rejects_chatter(self):
        env = self.make()
        obs, info = env.reset(stand=False)
        env.gait.stepped[:] = True
        for speed, side, travel, air, shuffle in (
            (.32, 0, .23, .22, False), (.32, 1, .23, .22, False),
            (-.32, 0, -.23, .22, False), (.32, 1, -.23, .22, True),
            (.32, 1, .23, .04, True), (.32, 1, .015, .21, True),
        ):
            obs["command"][:] = [speed, 0., 0.]
            env.gait.prev[side] = False
            env.gait.air[side] = air
            info["landing_world"][side, :2] = env.gait.anchor[side] + [travel, 0.]
            env.gait.score(info, obs, ZERO, env.data, env.dynamics.mass, 0., ZERO)
            metrics = info["metrics"]
            self.assertEqual(bool(metrics["shuffle"]), shuffle)
            if not shuffle:
                self.assertGreater(metrics["stride"], .95)
                self.assertEqual(metrics["alternation"], 1.)

    def test_first_loaded_substep_is_not_end_of_control_step(self):
        env = self.make()
        env.reset(seed=0, level=1, stand=False)
        # A deliberate edge landing with horizontal velocity. No policy involved.
        d = env.data
        d.qpos[0], d.qpos[2] = .251, d.qpos[2] + .0012
        d.qvel[:3] = [.95, 0., -.75]
        env.gait.prev[:] = False
        mj.mj_forward(env.model, d)
        _, _, _, _, info = env.step(ZERO)
        self.assertTrue(info["touchdown"].all())
        self.assertTrue(((0 <= info["landing_substep"]) & (info["landing_substep"] < 10)).all())
        self.assertTrue((info["slip"] > .45).all())
        for side in range(2):
            offsets = SOLE_POINTS - SOLE_CENTER
            initial = info["landing_world"][side] + offsets @ info["landing_rotation"][side].T
            end = info["foot_world"][side] + offsets @ d.xmat[env.feet.ids[side]].reshape(3, 3).T
            self.assertAlmostEqual(support_fraction(env.terrain, initial[:, :2], 0.), 1.)
            self.assertLess(support_fraction(env.terrain, end[:, :2], 0.), .999)

    def test_depth_is_optical_z_and_robot_occlusion_is_invalid(self):
        env = self.make(camera=Camera(width=72, height=48))
        obs, _ = env.reset(seed=3, stand=False)
        p = env.pose[:3] + env.camera.offset
        world = p + obs["depth"][..., None] * env.rays
        valid = obs["depth"] > 0
        self.assertTrue(valid.any() and not valid.all())
        np.testing.assert_allclose(world[valid, 2], 0., atol=2e-6)
        self.assertTrue((env.model.geom_bodyid[env.sensors.ids[~valid.ravel()]] != 0).all())

    def test_wrist_occlusion_matches_scalar_raycast(self):
        env = self.make(camera=Camera(width=48, height=32))
        env.reset(level=1, stand=False)
        d, m = env.data, env.model
        action = ZERO.copy()
        action[14:] = [-1., 0., 0., 1.] * 2
        d.qpos[7:] = action_target(action)
        mj.mj_forward(m, d)
        self.assertTrue((m.body_bvhadr[1:] >= 0).any())
        origin = d.qpos[:3] + env.camera.offset
        image = env.sensors._depth(m, d)
        geom = np.empty(1, dtype=np.int32)
        for ray, actual in zip(env.rays.reshape(-1, 3), image.flat):
            z = mj.mj_ray(m, d, origin, ray, None, True, -1, geom)
            if not env.camera.near <= z <= env.camera.far or m.geom_bodyid[geom[0]]:
                z = 0.
            self.assertAlmostEqual(actual, z, places=5)

    def test_actor_does_not_depend_on_ground_truth_translation(self):
        env = self.make()
        obs, _ = env.reset(seed=12, stand=False)
        env.data.qpos[:2] += [.41, -.2]
        mj.mj_forward(env.model, env.data)
        second = env._observe()
        for k in ("command", "goal", "imu", "dq", "q"):
            np.testing.assert_allclose(obs[k], second[k], atol=1e-7)

    def test_blind_return_and_reset_flush_delayed_depth(self):
        env = self.make(task="fmn")
        obs, _ = env.reset(seed=0, stand=False, level=2)
        env.sensors.delays["depth"] = 2
        # Synthetic odometry arrival checks the state machine, not traversal skill.
        env.nav.xy[:] = env.terrain.goal
        env.nav.dwell = 8
        obs, *_ = env.step(ZERO)
        self.assertFalse(env.nav.returning)
        for _ in range(8):
            obs, _, _, _, info = env.step(ZERO)
            self.assertTrue(info["returning"] and not info["outbound_reached"])
            self.assertFalse(info["success"] or obs["depth"].any() or obs["valid"][0])
            self.assertLess(obs["command"][0], 0.)
        self.assertGreater(float(obs["age"][0]), .15)
        obs, info = env.reset(seed=1, stand=False, level=3)
        self.assertFalse(info["returning"])
        self.assertTrue(obs["valid"][0])
        self.assertEqual(obs["age"][0], 0.)


if __name__ == "__main__":
    unittest.main()
