"""Physical fixtures exercise completion and rejection, not learned policies."""
import os
import unittest

import mujoco as mj
import numpy as np

from .contract import ACTOR_SHAPES, Camera, action_target, validate_actor
from .env import Q1Env
from .registry import TASKS, task_spec

MODEL = os.environ.get("Q1_MODEL")
ZERO = np.zeros(22, np.float32)
CAMERA = Camera(width=48, height=32)


class Registry(unittest.TestCase):
    def test_tasks_are_scoped(self):
        self.assertEqual(task_spec("fmn").id, "round_trip")
        self.assertEqual(task_spec("long").id, "legacy")
        for family, other in (("fmn", "mixed"), ("long", "climb")):
            with self.assertRaises(ValueError):
                task_spec(family, other)


@unittest.skipUnless(MODEL, "set Q1_MODEL to an external Q1 V3 XML")
class PhysicalTasks(unittest.TestCase):
    def make(self, task, level=0, family="fmn", **kwargs):
        env = Q1Env(MODEL, family, task_id=task, level=level, camera=CAMERA, dr=False, **kwargs)
        env.reset(stand=False)
        return env

    @staticmethod
    def place(env, xy, surface):
        """Relocate a stationary fixture and recompute actual contact constraints."""
        env.data.qpos[:2] = xy
        env.data.qpos[2] = env.start_z + surface
        env.data.qvel[:] = 0.
        mj.mj_forward(env.model, env.data)
        env.feet.clear()
        env.feet.record(env.data, env.data.qvel)
        return env._info(env.pose)

    def test_registered_physics_and_actor_boundary_every_level(self):
        count = 0
        for family, tasks in TASKS.items():
            for name, spec in tasks.items():
                for level in spec.levels:
                    with self.subTest(task=name, level=level, family=family):
                        env = self.make(name, level, family, max_steps=8)
                        self.assertEqual(env.substeps, 10)
                        self.assertAlmostEqual(env.pose[2] - env.start_z, env.terrain.height(0., 0.))
                        self.assertTrue(env.obs["depth"].any())
                        for tick in range(8):
                            obs, reward, term, trunc, info = env.step(ZERO)
                            self.assertEqual(set(obs), set(ACTOR_SHAPES))
                            self.assertEqual(info["task_id"], name)
                            self.assertEqual(info["mode"], spec.mode)
                            self.assertFalse(term or info["success"])
                            self.assertEqual(trunc, tick == 7)
                            self.assertTrue(np.isfinite([reward, info["task_reward"]]).all())
                        self.assertEqual(info["termination"], "timeout")
                        with self.assertRaises(ValueError):
                            validate_actor(dict(obs, **{"contact": info["contact"]}), CAMERA)
                        count += 1
        self.assertEqual(count, 134)

    def test_physical_stairs_and_bounded_climb_map(self):
        up, down = (self.make(name, 3) for name in ("stairs_up", "stairs_down"))
        self.assertGreater(down.pose[2] - up.pose[2], .30)
        self.assertGreater(up.terrain.end_z, .30)
        self.assertEqual(down.terrain.end_z, 0.)
        env = self.make("climb", 4)
        for sign in (-1., 0., 1.):
            target = action_target(ZERO + sign, "climb")
            self.assertTrue((target >= env.model.jnt_range[1:, 0]).all())
            self.assertTrue((target <= env.model.jnt_range[1:, 1]).all())
            np.testing.assert_array_equal(target, action_target(ZERO + sign, "traverse"))
        np.testing.assert_array_equal(action_target(ZERO), action_target(ZERO, "climb"))
        self.assertGreater(action_target(ZERO+1, "climb")[3], action_target(ZERO+1)[3])

    def test_climbing_requires_deck_loading_and_trunk_clear_of_edge(self):
        env = self.make("climb", 2)
        monitor = env.monitor
        top = monitor.platform_height
        edge = env.terrain.boxes[0, 0]
        info = self.place(env, [edge-.02, 0.], top)
        self.assertFalse(monitor.top_support(env.data, info))
        info = self.place(env, [monitor.center[0], env.terrain.boxes[0, 3]-.01], top)
        self.assertEqual(int((info["platform_load"] > 3.).sum()), 1)
        self.assertFalse(monitor.top_support(env.data, info))
        # Use an offset posture, away from the nominal XY goal.
        self.place(env, monitor.center + [.18, -.18], top)
        for tick in range(65):
            _, _, ended, _, info = env.step(ZERO)
            if ended:
                break
        self.assertTrue(info["success"] and info["platform_reached"])
        self.assertEqual(info["top_hold"], 50)
        self.assertGreater(info["goal_error_m"], .20)

    def test_down_requires_summit_then_ground_hold(self):
        env = self.make("climb_down", 1)
        self.place(env, env.terrain.exit_goal, 0.)
        _, _, _, _, info = env.step(ZERO)
        self.assertFalse(info["success"] or info["platform_reached"])
        env.reset(stand=False)
        self.place(env, env.terrain.goal, env.terrain.end_z)
        for _ in range(60):
            _, _, ended, _, info = env.step(ZERO)
            self.assertFalse(ended or info["success"])
        self.assertTrue(info["platform_reached"])
        self.place(env, env.terrain.exit_goal, 0.)
        for _ in range(60):
            _, _, ended, _, info = env.step(ZERO)
            if ended:
                break
        self.assertTrue(info["success"] and info["platform_reached"])
        self.assertFalse(info["on_platform"])

    def test_wrist_and_knee_support_but_body_impact_fails(self):
        env = self.make("climb", 4)
        # Fixed V3 poses, each giving one real upward-facing platform contact.
        for dx, z, leg, arm in ((-.209, .42157, (-.2, .4, -.225), (-.8, 1.4)),
                                (-.16664, .60551, (-1.8, 2.3, .37), (1.3, 1.2))):
            d = env.data
            d.qpos[[7, 10, 11]] = leg
            d.qpos[[21, 24]] = arm
            d.qpos[0] = env.terrain.boxes[0, 0] + dx
            d.qpos[2] = z
            d.qvel[2] = -.35
            mj.mj_forward(env.model, d)
            env.feet.clear()
            env.feet.record(d, d.qvel)
            self.assertGreater(env.feet.assist_force, 3.)
            self.assertFalse(env.feet.body_hit)
            self.assertFalse(env.feet.load.any())
        env.reset(stand=False)
        env.data.qpos[0] = env.terrain.boxes[0, 0] - .06
        _, _, ended, _, info = env.step(ZERO)
        self.assertTrue(ended and info["body_hit"] and info["fell"])
        self.assertFalse(info["success"])

    def test_idle_cannot_pass_command_sequence(self):
        env = self.make("velocity")
        stages = set()
        for _ in range(510):
            stages.add(env.stage)
            _, _, ended, _, info = env.step(ZERO)
            if ended:
                break
        self.assertEqual(stages, {"ready", *info["moves"], "stop"})
        self.assertTrue(info["settled"])
        self.assertLess(info["tracking_score"], .05)
        self.assertEqual(info["termination"], "incomplete")
        self.assertFalse(info["success"])

    def test_gate_bypass_and_missed_pause_fail_even_after_stopping(self):
        for name in ("corridor", "start_stop", "hurdles", "stairs_down", "ramp"):
            env = self.make(name, 3)
            # Simulate all other prerequisites, then skip the actual crossing or pause.
            env.monitor.leg_cycles[:] = 3
            env.monitor.next_gate = len(env.monitor.route) - 1
            self.place(env, env.terrain.goal, env.terrain.end_z)
            for _ in range(65):
                _, _, ended, _, info = env.step(ZERO)
                if ended:
                    break
            self.assertTrue(info["settled"], name)
            self.assertEqual(info["termination"], "incomplete", name)
            self.assertFalse(info["success"], name)

    def test_sill_requires_crossing_not_proximity_or_foot_hit(self):
        env = self.make("threshold", 3)
        env.reset(seed=17, stand=False)
        gates = env.monitor
        x, low, high = gates.gates[0]
        self.assertFalse(gates.cross_gate(np.array([x-.099, 0.])))
        self.assertFalse(gates.cross_gate(np.array([x-.09, high+.2])))
        self.assertFalse(gates.cross_gate(np.array([x+.01, high+.2])))
        self.assertFalse(gates.cross_gate(np.array([x-.01, 0.])))
        self.assertTrue(gates.cross_gate(np.array([x+.01, 0.])))

    def test_sustained_wall_support_is_disqualifying(self):
        env = self.make("corridor", 3)
        env.reset(seed=17, stand=False)
        # Move a wrist into the wall and replay the measured contact at 50 Hz.
        left = env.model.geom("barrier_wall_left")
        info = self.place(env, [left.pos[0], left.pos[1] - left.size[1] - .17], 0.)
        self.assertGreater(info["obstacle_force"], 8.)
        self.assertLess(info["obstacle_force"], 180.)
        info["metrics"] = {}
        for i in range(10):
            ended = env.monitor.step(env, info, env.obs, env.stage)
            self.assertEqual(ended, i == 9)
        self.assertEqual(info["termination"], "collision")
        self.assertEqual(env.monitor.collisions, 1)

    def test_simultaneous_hops_cannot_pass_as_walking(self):
        env = self.make("flat")
        monitor = env.monitor
        info = env._info(env.pose)
        for contact in ((False, False), (False, True), (True, False)):
            info.update(contact=np.array(contact), touchdown=np.zeros(2, bool))
            for _ in range(5):
                monitor.record_contacts(info)
            info.update(contact=np.ones(2, bool), touchdown=~np.array(contact))
            monitor.record_contacts(info)
            if not any(contact):
                self.assertFalse(monitor.leg_cycles.any())
        np.testing.assert_array_equal(monitor.leg_cycles, [1, 1])


if __name__ == "__main__":
    unittest.main()
