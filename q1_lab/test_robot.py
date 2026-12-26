"""CPU checks for Q1 USD conversion and the native Newton articulation."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from q1_core.contract import JOINTS, NOMINAL
from q1_core.prepare import FOOT_BODIES, FOOT_SPHERE_POSITIONS, FOOT_SPHERE_RADIUS, load_model
from q1_lab.robot import STAND_HEIGHT, robot_cfg


@unittest.skipUnless(os.environ.get("Q1_MODEL"), "set Q1_MODEL to the external, verified Q1 XML")
class RobotTests(unittest.TestCase):
    def setUp(self):
        self.model_path = Path(os.environ["Q1_MODEL"])
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory()))

    def test_usd_cache_and_collision_shapes(self):
        import newton
        from pxr import Usd, UsdGeom, UsdPhysics

        cfg = robot_cfg(self.model_path, self.cache)
        path = Path(cfg.spawn.usd_path)
        prepared = self.cache / "verified.xml"
        prepared.write_bytes(load_model(self.model_path))
        self.assertEqual(robot_cfg(prepared, self.cache).spawn.usd_path, str(path))
        prepared.write_bytes(b"<mujoco/>")
        with self.assertRaisesRegex(ValueError, "Unsupported Q1 XML"):
            robot_cfg(prepared, self.cache)

        stage = Usd.Stage.Open(str(path))
        for foot in FOOT_BODIES:
            prim = stage.GetPrimAtPath(f"/Q1/{foot}")
            for sphere, position in zip(prim.GetChildren(), FOOT_SPHERE_POSITIONS, strict=True):
                self.assertTrue(sphere.HasAPI(UsdPhysics.CollisionAPI))
                self.assertAlmostEqual(UsdGeom.Sphere(sphere).GetRadiusAttr().Get(), FOOT_SPHERE_RADIUS)
                pose = UsdGeom.Xformable(sphere).GetLocalTransformation()
                np.testing.assert_allclose(tuple(pose.ExtractTranslation()), np.fromstring(position, sep=" "))

        builder = newton.ModelBuilder()
        builder.add_usd(stage)
        np.testing.assert_allclose(sum(builder.body_mass), 16.917288, atol=1e-6)
        self.assertEqual(builder.articulation_label, ["/Q1/pelvis"])
        self.assertEqual(builder.joint_type.count(newton.JointType.FREE), 1)
        self.assertEqual(builder.joint_type.count(newton.JointType.FIXED), 3)
        self.assertEqual(builder.joint_type.count(newton.JointType.REVOLUTE), len(JOINTS))

        colliders = [label for label, flags in zip(builder.shape_label, builder.shape_flags)
                     if flags & newton.ShapeFlags.COLLIDE_SHAPES]
        for side in ("left", "right"):
            for link, count in (("wrist_yaw", 2), ("knee", 1), ("ankle_roll", 5)):
                self.assertEqual(sum(f"/{side}_{link}_link/" in label for label in colliders), count)

    def test_native_articulation_kinematics_and_pd(self):
        import mujoco
        import torch
        from isaaclab.app import launch_simulation
        from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
        from isaaclab.sim import SimulationCfg, SimulationContext
        from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg

        from q1_core.randomization import ARMATURE, KD, KP

        model = mujoco.MjModel.from_xml_string(load_model(self.model_path).decode())
        reference = mujoco.MjData(model)
        sim_cfg = SimulationCfg(
            device="cpu", dt=0.002, gravity=(0., 0., 0.),
            physics=NewtonCfg(solver_cfg=MJWarpSolverCfg(), use_cuda_graph=False),
        )
        scene_cfg = InteractiveSceneCfg(num_envs=2, env_spacing=3.0)
        scene_cfg.robot = robot_cfg(self.model_path, self.cache)
        with launch_simulation(sim_cfg):
            sim = SimulationContext(sim_cfg)
            scene = InteractiveScene(scene_cfg)
            sim.reset()
            robot = scene["robot"]
            self.assertFalse(robot.is_fixed_base)
            self.assertEqual(tuple(robot.joint_names), JOINTS)
            self.assertEqual(len(robot.body_names), 26)
            indices = [model.body(name).id for name in robot.body_names]
            masses = robot.data.body_mass.torch.numpy()
            np.testing.assert_allclose(masses, np.tile(model.body_mass[indices], (2, 1)), atol=1e-6)
            np.testing.assert_allclose(masses.sum(axis=1), 16.917288, atol=1e-6)
            np.testing.assert_allclose(robot.data.body_com_pos_b.torch, np.tile(model.body_ipos[indices], (2, 1, 1)),
                                       atol=1e-7)
            inertia = []
            for index in indices:
                rotation = np.empty(9)
                mujoco.mju_quat2Mat(rotation, model.body_iquat[index])
                basis = rotation.reshape(3, 3)
                inertia.append((basis @ np.diag(model.body_inertia[index]) @ basis.T).ravel())
            np.testing.assert_allclose(robot.data.body_inertia.torch, np.tile(inertia, (2, 1, 1)), atol=1e-7)
            actual_limits = robot.data.joint_pos_limits.torch.numpy()
            np.testing.assert_allclose(actual_limits, np.tile(model.jnt_range[1:], (2, 1, 1)), atol=1e-6)
            np.testing.assert_allclose(robot.data.joint_armature.torch, np.tile(ARMATURE, (2, 1)))
            nominal = robot.data.default_joint_pos.torch
            np.testing.assert_array_equal(nominal, np.tile(NOMINAL, (2, 1)))

            # Move every joint in the second world to exercise nontrivial rotations and both arms.
            poses = nominal.clone()
            poses[1] += torch.linspace(-0.11, 0.11, len(JOINTS))
            robot.write_joint_position_to_sim_index(position=poses)
            sim.forward()
            actual = robot.data.body_link_pose_w.torch.numpy()
            for env_id, pose in enumerate(poses.numpy()):
                reference.qpos[:3] = scene.env_origins[env_id].numpy() + (0., 0., STAND_HEIGHT)
                reference.qpos[7:] = pose
                mujoco.mj_forward(model, reference)
                np.testing.assert_allclose(actual[env_id, :, :3], reference.xpos[indices], atol=1e-6)
                reference_xyzw = reference.xquat[indices][:, [1, 2, 3, 0]]
                alignment = np.sum(actual[env_id, :, 3:] * reference_xyzw, axis=1)
                np.testing.assert_allclose(np.abs(alignment), 1.0, atol=1e-6)

            limits = np.tile(model.jnt_actfrcrange[1:, 1], (2, 1))
            np.testing.assert_array_equal(robot.data.joint_effort_limits.torch, limits)
            displacement = torch.stack((torch.full_like(poses[0], 0.04), torch.full_like(poses[1], -3.0)))
            desired_velocity = torch.full_like(poses, 0.1)
            robot.actuators.target_command.set_position_index(value=poses + displacement)
            robot.actuators.target_command.set_velocity_index(value=desired_velocity)
            scene.write_data_to_sim()
            sim.step(render=False)
            scene.update(sim_cfg.dt)
            expected = displacement.numpy() * KP + desired_velocity.numpy() * KD
            np.testing.assert_allclose(robot.actuators.computed_effort.torch, expected, atol=2e-5)
            np.testing.assert_allclose(robot.actuators.applied_effort.torch, np.clip(expected, -limits, limits),
                                       atol=2e-5)
