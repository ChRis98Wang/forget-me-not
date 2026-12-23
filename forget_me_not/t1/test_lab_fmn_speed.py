"""Isaac Lab's batched FMN toy math, independent of Newton and a server GPU."""
import unittest

import mujoco
import numpy as np
import torch

from . import gait, lab_task, waypoint
from .env import T1Env
from .test_lab_task import batch, data_from, state_from


CFG = dict(terrain="toys", command_mode="waypoint", adaptive_speed=True, speed=.20,
           frequency=1.65, duty=.60, approach_m=.5, difficulty=.4, waypoint_forward_cap=1.,
           toy_corridor=True, route_guard=True, camera="tof_v25")


class LabFastWaypointTests(unittest.TestCase):
    def test_batched_fast_clock_reverse_and_braking(self):
        env = T1Env(**CFG)
        env.reset()
        for device in (["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]):
            with self.subTest(device=device):
                task = lab_task.Task(env.model, CFG, device)
                state = dict(phase=torch.tensor([.0134, .2176], device=device),
                             speed=torch.zeros(2, device=device))
                refs = [gait.GaitState(float(p)) for p in state["phase"].cpu()]
                actions = np.random.default_rng(22).uniform(-.1, .1, (2, 12)).astype(np.float32)
                action = torch.as_tensor(actions, device=device)
                proprio = torch.zeros((2, 6), device=device)
                proprio[:, 5] = -1.
                peak = 0.
                for tick in range(82):
                    distance = .83 if tick < 42 else .02
                    commands = np.array([[distance, 0., 0., 1., 5.], [-.83, 0., 0., 1., 5.]], np.float32)
                    cmd = torch.as_tensor(commands, device=device)
                    obs = dict(command=cmd, proprio=proprio)
                    state.update(wp_command=cmd, wp_cruise=task.cruise(state, obs))
                    ctrl, phase, speed, stance, lift = task.targets(state, action)
                    state.update(phase=phase, speed=speed)
                    for i, s in enumerate(refs):
                        cruise = waypoint.cruise(np, commands[i], .20, 1., previous=s.speed, forward_cap=1.)
                        vx = waypoint.gait_speed(np, commands[i], cruise)
                        refs[i] = ref = gait.advance(s, vx, fast=True)
                        np.testing.assert_allclose([phase[i].cpu(), speed[i].cpu()],
                                                   [ref.phase, ref.speed], atol=3.e-6)
                        np.testing.assert_allclose(ctrl[i].cpu(), gait.targets(ref, actions[i]), atol=2.e-5)
                        np.testing.assert_array_equal(stance[i].cpu(), gait.clock(ref)[0])
                        np.testing.assert_allclose(lift[i].cpu(), gait.clock(ref)[1], atol=2.e-6)
                    peak = max(peak, float(speed[0]))
                self.assertAlmostEqual(peak, 1.)
                self.assertAlmostEqual(float(speed[0]), 0.)
                self.assertAlmostEqual(float(speed[1]), -.24)

    def test_native_guard_reward_and_unchanged_gates(self):
        envs = [T1Env(**CFG, seed=i) for i in range(3)]
        for env, y, vy in zip(envs, [.32, .32, .02], [.25, -.25, .25]):
            env.reset()
            env.path[:, 1] = 0.
            env.data.qpos[1] = y
            env.data.qvel[1] = vy
            mujoco.mj_forward(env.model, env.data)
            env._observe()
        task = lab_task.Task(envs[0].model, CFG, "cpu")
        state = state_from(envs)
        state["toy_segment_hit"] = torch.zeros(3, dtype=torch.bool)
        before = data_from(envs)
        obs = task.observe(before, state)
        self.assertEqual(obs["command"].shape, (3, 5))
        state.update(wp_command=obs["command"], wp_cruise=task.cruise(state, obs))
        action = torch.zeros((3, 12))
        _, phase, speed, stance, lift = task.targets(state, action)
        _, rewards, _, _, info = zip(*(e.step(np.zeros(12)) for e in envs))
        state.update(events=batch([e.tick_events for e in envs]), peak=batch([e.tick_peak for e in envs]))
        args = (data_from(envs), state, action, phase, speed, stance, lift,
                batch([i["contacts"] for i in info]), torch.zeros(3, dtype=torch.bool), before.qpos[:, :2])
        _, metrics, _ = task.finish(*args)
        np.testing.assert_allclose(metrics["reward"], rewards, atol=2.e-4)
        unguarded = lab_task.Task(envs[0].model, dict(CFG, route_guard=False), "cpu")
        _, plain, _ = unguarded.finish(*args)
        delta = metrics["reward"] - plain["reward"]
        self.assertLess(float(delta[0]), -.12)
        self.assertGreater(float(delta[1]), .0)
        self.assertEqual(float(delta[2]), 0.)
        for key in ("done", "gate_reward", "success", "arrived", "toy_clean_gate"):
            torch.testing.assert_close(metrics[key], plain[key])
