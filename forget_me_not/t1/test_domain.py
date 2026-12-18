"""Randomized model readback, transport clocks and asynchronous Warp resets."""
import importlib.util
import unittest

import mujoco
import numpy as np
import torch

from . import domain, gait
from .env import T1Env, _scene


class DomainTests(unittest.TestCase):
    def test_reset_streams_and_safe_start(self):
        mask = np.ones(512, bool)
        draws = domain.Episodes(len(mask), 42, "wbc")
        p = draws.reset(mask)
        self.assertEqual(set(p["delay"]), set(domain.DELAY_TICKS))
        self.assertFalse(p["feedback_delay"].any())
        before = {k: v.copy() for k, v in p.items()}
        mask[1:] = False
        draws.reset(mask)
        for key in p:
            np.testing.assert_array_equal(before[key][1:], p[key][1:])
        self.assertNotEqual(before["key"][0], p["key"][0])
        m = _scene([])
        d = mujoco.MjData(m)
        starts = np.tile(m.key("home").qpos, (len(mask), 1))
        speeds = domain.initial(p, starts)
        np.testing.assert_equal(speeds[:, domain.WHEELS], p["wheel0"])
        for q in starts:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            self.assertEqual(d.ncon, 0, "T1 should start clear of ground and other limbs")

    def test_pd_and_contact(self):
        env = T1Env(seed=55, dr_preset="wbc")
        env.reset()
        m, d, p = env.model, env.data, env.dr_state
        kp = 80 * p["kp"][0] * p["strength"][0]
        kd = 4 * p["kd"][0] * p["strength"][0]
        d.qvel[domain.DOF] = np.linspace(-.9, .9, 12)
        mujoco.mj_forward(m, d)
        target = kp * (d.ctrl - d.qpos[domain.DOF + 1] + p["motor_offset"][0]) - kd*d.qvel[domain.DOF]
        np.testing.assert_allclose(d.actuator_force, np.clip(target, -32., 32.), atol=1.e-5)
        np.testing.assert_allclose(m.dof_damping[domain.WHEELS], .5)
        d.qpos[2] -= .004
        mujoco.mj_forward(m, d)
        self.assertGreater(d.ncon, 0)
        self.assertTrue(np.all(d.contact.dim == 6))
        np.testing.assert_allclose(d.contact.friction[:, :2], p["mu"][0])
        np.testing.assert_allclose(d.contact.friction[:, 3:], p["rolling"][0])


@unittest.skipUnless(importlib.util.find_spec("mujoco.mjx") and importlib.util.find_spec("warp"),
                     "Install with ./t1.sh install mjx")
class WarpDomainTest(unittest.TestCase):
    def test_mixed_delays_and_partial_reset(self):
        from .mjx_env import WarpEnv
        from .train import EpisodeTracker

        cfg = dict(terrain="stones", camera="tof_main", stable=True, difficulty=.35,
                   dr_preset="deploy", vision_dr="strong")
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        count = 4
        env = WarpEnv(count, cfg, 42, device)
        self.addCleanup(env.close)
        obs = env.reset()
        tracker = EpisodeTracker(count, cfg, None)
        for i in range(count):
            other = T1Env(seed=42+i, **cfg)
            ref = other.reset()
            for k in ("proprio", "height", "pose", "command", "velocity"):
                np.testing.assert_allclose(obs[k][i].cpu().numpy(), ref[k], atol=2.e-5, err_msg=k)
            # Float32 raycasting may land on the adjacent depth quantum.
            diff = np.abs(obs["depth"][i].cpu().numpy() - ref["depth"])
            self.assertLess(diff.mean(), .0002)
            for name in (*domain.model_fields(np, other.model, other.dr_state), *domain.WarpConstants.names):
                np.testing.assert_allclose(np.asarray(getattr(env.model, name))[i],
                                           getattr(other.model, name), atol=1.e-5, rtol=1.e-5)
        self.assertEqual(set(np.asarray(env.params["feedback_delay"])), {0, 1})
        lag = np.asarray(env.params["delay"])
        self.assertIn(10, lag)
        self.assertLess(lag.min(), 10)
        mask = np.arange(count) == 0
        for tick in range(1, 7):
            before = obs
            ctrl = np.array(env.state["last_ctrl"])
            obs, metrics, done, _, _ = env.step_torch(torch.zeros((count, 12), device=device), tracker)
            self.assertFalse(done.any())
            self.assertFalse(metrics["numeric_reset"].any())
            expected = np.where((lag == 10)[:, None], ctrl, np.asarray(env.state["last_ctrl"]))
            np.testing.assert_allclose(np.asarray(env.data.ctrl), expected, atol=1.e-6)
            if tick != 5:
                torch.testing.assert_close(obs["depth"], before["depth"], atol=0, rtol=0)
            else:
                self.assertFalse(torch.equal(obs["depth"], before["depth"]))
        old = {k: np.array(env.state[k]) for k in ("last_ctrl", "sensor", "delivered", "camera_poses")}
        first = np.array(env.params["key"])
        old_optics = np.array(env.optics["key"])
        reset = env.reset_done(mask, dict(cfg, terrain="flat"))
        for key in reset:
            torch.testing.assert_close(reset[key][1:], obs[key][1:], atol=1e-6, rtol=1e-6)
        for name, value in old.items():
            np.testing.assert_array_equal(np.asarray(env.state[name])[1:], value[1:])
        for old_key, new_key in ((first, env.params["key"]), (old_optics, env.optics["key"])):
            np.testing.assert_array_equal(np.asarray(new_key) != old_key, mask)
        poses = np.asarray(env.state["camera_poses"])[0]
        np.testing.assert_array_equal(poses, np.broadcast_to(poses[0], poses.shape))
        np.testing.assert_allclose(np.asarray(env.state["last_ctrl"])[0], gait.HOME)
        self.assertTrue(reset["fresh"][0])
