"""Cross-check the Isaac Lab tensor task with native T1 rollouts, without JAX or a GPU."""
import unittest
from types import SimpleNamespace

import mujoco
import numpy as np
import torch

from . import challenges, gait, lab_task
from .env import T1Env, _PIT, _STAGES


def batch(values):
    a = torch.from_numpy(np.stack(values))
    return a.float() if a.is_floating_point() else a


def data_from(envs):
    return SimpleNamespace(**{
        key: batch([getattr(e.data, key) for e in envs])
        for key in ("qpos", "qvel", "xmat", "site_xpos")
    })


def state_from(envs):
    def pack(name):
        return batch([getattr(e, name) for e in envs])

    count = len(envs)
    state = dict(phase=torch.tensor([e.state.phase for e in envs]),
                 speed=torch.tensor([e.state.speed for e in envs]),
                 prev=pack("prev"), layout=pack("boxes"), steps=pack("steps").int(),
                 stones=torch.tensor([e.terrain == "stones" for e in envs]),
                 stage=torch.tensor([_STAGES.index(e.stage) for e in envs], dtype=torch.int32),
                 waited=pack("waited").int())
    if envs[0].command_mode == "waypoint":
        state.update(path=pack("path"), wp_index=pack("wp_index").int())
    if envs[0].stair_velocity:
        state.update(program=pack("program"), stage_tick=pack("stage_tick").int())
    if envs[0].terrain == "toys":
        state.update(total=pack("toy_count"), worst=pack("toy_peak"),
                     peak=torch.zeros(count), events=torch.zeros(count, dtype=torch.int32))
    return state


class LabTaskParity(unittest.TestCase):
    def test_native_observations_and_rollout_terms(self):
        for terrain, mode in (("flat", "route"), ("stones", "route"), ("stones", "waypoint"),
                              ("bridge", "waypoint"), ("bridge", "direct"),
                              ("toys", "waypoint"), ("toys", "direct")):
            with self.subTest(terrain=terrain, mode=mode):
                cfg = dict(terrain=terrain, stable=True, camera="tof_v25", approach_m=.5,
                           command_mode="waypoint" if mode == "waypoint" else "velocity",
                           stair_velocity=mode == "direct", adaptive_speed=terrain in ("toys", "bridge"))
                envs = [T1Env(seed=i, **cfg) for i in (13, 98)]
                refs = [e.reset() for e in envs]
                spec = lab_task.Task(envs[0].model, cfg, "cpu")
                state = state_from(envs)
                rng = np.random.default_rng(14)
                for _ in range(6):
                    data = data_from(envs)
                    obs = spec.observe(data, state)
                    for key, value in obs.items():
                        expected = np.stack([r[key] for r in refs])
                        np.testing.assert_allclose(value.numpy(), expected, atol=3.e-5, err_msg=key)
                    if spec.waypoint:
                        state.update(wp_command=obs["command"], wp_cruise=spec.cruise(state, obs))
                    if spec.stair_velocity:
                        state["velocity_cmd"] = obs["command"]
                    actions = rng.uniform(-.05, .05, (len(envs), 12)).astype(np.float32)
                    action = torch.from_numpy(actions)
                    ctrl, phase, speed, stance, lift = spec.targets(state, action)
                    refs, rewards, _, _, info = zip(*(e.step(a) for e, a in zip(envs, actions)))
                    np.testing.assert_allclose(ctrl, np.stack([e.data.ctrl for e in envs]), atol=3.e-6)
                    result = data_from(envs)
                    original = result.qpos.clone()
                    contacts = batch([i["contacts"] for i in info])
                    state, metrics, progress = spec.finish(
                        result, state, action, phase, speed, stance, lift, contacts,
                        torch.zeros(len(envs), dtype=torch.bool), data.qpos[:, :2])
                    torch.testing.assert_close(result.qpos, original)
                    np.testing.assert_allclose(metrics["reward"], rewards, atol=.0002)
                    np.testing.assert_allclose(progress, [i["progress"] for i in info], atol=1.e-6)
                    for k, v in metrics.items():
                        if k in info[0]:
                            np.testing.assert_allclose(v, [i[k] for i in info], atol=2.e-5, err_msg=k)

    def test_terminal_gates_and_toy_contact_accounting(self):
        cfg = dict(terrain="toys", command_mode="waypoint", wait_s=.1)
        envs = [T1Env(seed=i, **cfg) for i in range(6)]
        for e in envs:
            e.reset()
        spec = lab_task.Task(envs[0].model, cfg, "cpu")
        data = data_from(envs)
        state = state_from(envs)
        # Two home arrivals, a far gate, an expired dwell, a timeout, a pit-free fall.
        state["stage"][:] = torch.tensor([2, 2, 0, 1, 0, 0])
        state["wp_index"][:] = torch.tensor([0, 0, 5, 5, 1, 1])
        state["waited"][3] = spec.wait - 1
        state["steps"][4] = spec.limits[0] - 1
        state["events"][1] = 1
        state["peak"][1] = 50.
        data.qpos[:2, :2] = 0.
        data.qpos[2:4, :2] = state["path"][2:4, -1]
        data.qpos[5, 2] = .15
        obs = spec.observe(data, state)
        state.update(wp_command=obs["command"], wp_cruise=spec.cruise(state, obs))
        a = torch.zeros((6, 12))
        _, phase, speed, stance, lift = spec.targets(state, a)
        state, metrics, _ = spec.finish(data, state, a, phase, speed, stance, lift, stance,
                                        torch.zeros(6, dtype=torch.bool), data.qpos[:, :2].clone())
        self.assertEqual(metrics["arrived"].tolist(), [True, True, False, False, False, False])
        self.assertEqual(metrics["success"].tolist(), [True, False, False, False, False, False])
        self.assertTrue(metrics["gentle"][1])
        self.assertTrue(metrics["toy_first_hit"][1])
        self.assertEqual(metrics["toy_back_events"][1], 1)
        self.assertEqual(metrics["gate_reward"].tolist(), [0., 0., 8., 6., -8., 0.])
        self.assertEqual(metrics["done"].tolist(), [True, True, False, False, True, True])
        self.assertTrue(metrics["timeout_out"][4])
        self.assertTrue(metrics["fall"][5])
        self.assertEqual(state["stage"].tolist(), [2, 2, 1, 2, 0, 0])
        self.assertEqual(state["wp_index"].tolist(), [0, 0, 5, 4, 1, 1])
        self.assertEqual(state["wp_index"].dtype, torch.int32)

    def test_bridge_different_stair_heights_in_one_batch(self):
        cfg = dict(terrain="bridge", stair_velocity=True, adaptive_speed=True, camera="tof_v25")
        envs = [T1Env(seed=21, difficulty=d, **cfg) for d in (.0, 1.8)]
        for e in envs:
            e.reset()
            # Place a robot on each flight's top platform with equal local clearance.
            e.data.qpos[0] = e.boxes[3, 0]
            e.data.qpos[2] += e.boxes[3, 4]
            e.stage, e.stage_tick = "back", 62
            mujoco.mj_forward(e.model, e.data)
            e._observe()
        spec = lab_task.Task(envs[0].model, cfg, "cpu")
        data, state = data_from(envs), state_from(envs)
        state["velocity_cmd"] = spec.observe(data, state)["command"]
        self.assertTrue((state["velocity_cmd"][:, 0] < 0).all())
        action = torch.zeros((2, 12))
        _, phase, speed, stance, lift = spec.targets(state, action)
        _, rewards, _, _, info = zip(*(e.step(np.zeros(12)) for e in envs))
        result = data_from(envs)
        original = result.qpos.clone()
        contacts = batch([i["contacts"] for i in info])
        _, metrics, _ = spec.finish(result, state, action, phase, speed, stance, lift, contacts,
                                    torch.zeros(2, dtype=torch.bool), data.qpos[:, :2])
        torch.testing.assert_close(result.qpos, original)
        np.testing.assert_allclose(metrics["reward"], rewards, atol=2.e-4)

    def test_terrain_and_continuous_contacts(self):
        layout = torch.tensor([[[0., 0., .1, .1, .015]]] * 2)
        stones = torch.tensor([True, False])
        xy = torch.tensor([[[0., 0.], [.2, .2]]] * 2)
        ground = lab_task.ground(xy, layout, stones)
        torch.testing.assert_close(ground, torch.tensor([[.015, _PIT], [0., 0.]]))
        pos, half = lab_task.terrain_boxes(layout, stones)
        self.assertAlmostEqual(float((pos+half)[0, 0, 2]), .015)
        self.assertLess(float((pos+half)[1, 0, 2]), 0.)
        cooldown = torch.zeros((2, 2), dtype=torch.int32)
        for expected in ([2, 0], [0, 0]):
            cooldown, events = challenges.contact_events(
                lab_task.xp, cooldown, torch.tensor([[5., .6], [0., .49]]), 10)
            self.assertEqual(events.tolist(), expected)

    def test_signed_velocity_stop_and_in_place_recovery(self):
        speeds = [.2, -.1, .02, 0.]
        phase = [.1, .7, .9, .33]
        commands = [.1, -.24, 0., 0.]
        recover = [False, False, False, True]
        actions = torch.linspace(-1., 1., 48).reshape(4, 12)
        ctrl, _, _, stance, lift = lab_task.targets(
            torch.tensor(phase), torch.tensor(speeds), torch.tensor(commands),
            actions, 1.65, .60, torch.tensor(recover))
        for i in range(4):
            state = gait.advance(gait.GaitState(phase[i], speeds[i]), commands[i], recovery=recover[i])
            np.testing.assert_allclose(ctrl[i], gait.targets(state, actions[i].numpy()), atol=2.e-6)
            np.testing.assert_array_equal(stance[i], gait.clock(state)[0])
            np.testing.assert_allclose(lift[i], gait.clock(state)[1], atol=1.e-6)
