"""Check episode sampling, sensor isolation and 500 Hz timing in native MuJoCo."""
import unittest
from unittest.mock import patch

import mujoco
import numpy as np

from . import depth, gait, vision_dr
from .env import T1Env


class NativeDomainTests(unittest.TestCase):
    def test_flat_reset_does_not_accumulate_model_changes(self):
        env = T1Env(dr_preset="wbc", seed=21)
        other = T1Env(dr_preset="wbc", seed=21)
        first = env.reset()
        other.reset()
        original = env.model.body_mass.copy()
        env.step(np.zeros(12))
        # Poison the old model and sensor history before an asynchronous reset.
        env.model.body_mass[env._base] = 100.
        env.model.actuator_gainprm[:, 0] = 0.
        second = env.reset()
        ref = other.reset()
        self.assertFalse(np.array_equal(original, env.model.body_mass))
        self.assertFalse(np.array_equal(first["proprio"], second["proprio"]))
        for key in ref:
            np.testing.assert_array_equal(second[key], ref[key], err_msg=key)
        for key in ("body_mass", "body_inertia", "actuator_gainprm", "geom_friction"):
            np.testing.assert_array_equal(getattr(env.model, key), getattr(other.model, key))
        np.testing.assert_array_equal(env._last_ctrl, gait.HOME)
        self.assertTrue(np.all(env.model.geom_condim == 6))

    def test_delayed_targets_and_push_use_physics_ticks(self):
        env = T1Env(dr_preset="wbc", seed=11)
        step = mujoco.mj_step
        for delay in (4, 10):
            with self.subTest(delay=delay):
                env.reset()
                env.dr_state["delay"][0] = delay
                env.dr_state["push_tick"][0] = 12
                controls, pushes = [], []

                def record(model, data):
                    controls.append(data.ctrl.copy())
                    pushes.append(data.xfrc_applied[env._base].copy())
                    step(model, data)

                with patch.object(mujoco, "mj_step", record):
                    env.step(np.zeros(12))
                    first = gait.targets(env.state, np.zeros(12))
                    env.step(np.full(12, .1))
                    second = gait.targets(env.state, np.full(12, .1))
                expected = np.repeat([gait.HOME, first, second], [delay, 10, 10-delay], axis=0)
                np.testing.assert_allclose(controls, expected)
                np.testing.assert_array_equal(pushes[:12], 0.)
                self.assertTrue(np.any(pushes[12]))
                np.testing.assert_array_equal(env.data.xfrc_applied, 0.)

    def test_noisy_feedback_preserves_clock_action_and_true_labels(self):
        env = T1Env(dr_preset="deploy")
        env.reset()
        action = np.linspace(-.1, .1, 12)
        obs, reward, *_ = env.step(action)
        d = env.data
        rotation = d.xmat[env._base].reshape(3, 3)
        clean = gait.proprio(d.qvel[3:6], -rotation[2], d.qpos[env._q], d.qvel[env._qd], action, env.state)
        self.assertEqual(obs["proprio"].dtype, np.float32)
        self.assertFalse(np.array_equal(obs["proprio"][:30], clean[:30]))
        np.testing.assert_array_equal(obs["proprio"][30:], clean[30:])
        np.testing.assert_allclose(obs["pose"][:3], d.qpos[:3])
        np.testing.assert_allclose(obs["velocity"], rotation.T @ d.qvel[:3])
        np.testing.assert_allclose(obs["height"], .4 - d.qpos[2])
        self.assertTrue(np.isfinite(reward))

    def test_tof_perturbs_exposures_only_and_preserves_physics(self):
        for preset in ("off", "deploy"):
            with self.subTest(dr_preset=preset):
                cfg = dict(terrain="toys", camera="tof_main", stable=True, seed=17, dr_preset=preset)
                env, clean = T1Env(**cfg, vision_dr="strong"), T1Env(**cfg)
                obs, ref = env.reset(), clean.reset()
                np.testing.assert_array_equal(env.boxes, clean.boxes)
                self.assertFalse(np.array_equal(obs["depth"], ref["depth"]))
                self.assertEqual(obs["depth"].dtype, np.float32)
                params = env.visual_state
                exposed = depth.render(env.model, env.data, mount=env.mount + params["mount"][0],
                                       pitch_deg=env.pitch_deg + params["pitch"][0])
                expected = vision_dr.corrupt(np, params, np.zeros(1, np.int32), exposed[None], exposed[None])
                np.testing.assert_array_equal(obs["depth"], expected[0])
                for tick in range(1, 7):
                    previous = obs["depth"]
                    obs, reward, *_ = env.step(np.zeros(12))
                    ref, baseline, *_ = clean.step(np.zeros(12))
                    self.assertEqual(reward, baseline)
                    self.assertEqual(obs["fresh"], tick % 5 == 0)
                    if not obs["fresh"]:
                        np.testing.assert_array_equal(obs["depth"], previous)
                    for key in obs.keys() - {"depth"}:
                        np.testing.assert_array_equal(obs[key], ref[key], err_msg=key)

    def test_tof_latency_uses_historical_pose_on_current_camera_clock(self):
        env = T1Env(terrain="stones", camera="tof_main", vision_dr="strong")
        for latency in (0, 4):
            initial = env.reset()["depth"]
            p = env.visual_state
            p["latency"][0], p["freeze"][0] = latency, 0.
            for tick in range(1, 6):
                obs = env.step(np.zeros(12))[0]
                if tick == 5 - latency:
                    exposure = depth.render(env.model, env.data, mount=env.mount + p["mount"][0],
                                            pitch_deg=env.pitch_deg + p["pitch"][0])
            expected = vision_dr.corrupt(np, p, np.array([5]), exposure[None], initial[None])
            np.testing.assert_array_equal(obs["depth"], expected[0])
            np.testing.assert_allclose(obs["pose"][:3], env.data.qpos[:3])
