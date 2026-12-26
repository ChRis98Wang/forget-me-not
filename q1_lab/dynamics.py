"""Per-environment Q1 dynamics randomization and horizontal pelvis pushes."""

from math import tau

import torch
import warp as wp
from newton import ModelFlags

from isaaclab_newton.envs.mdp.events import rigid_body_material_bindings


class Dynamics:
    """Write physical parameters to the live Newton model after scene initialization."""

    def __init__(self, env):
        self.robot = env.scene["robot"]
        self._enabled = env.cfg.dr
        self._device = self.robot.device
        self._manager = env.sim.backend_manager
        if self._manager.shares_materials:
            raise ValueError("Q1 dynamics requires per-environment Newton contact materials")

        self._pelvis = [self.robot.body_names.index("pelvis")]
        self._total_mass = self.mass.detach().clone()
        if not torch.allclose(self._total_mass, torch.full_like(self._total_mass, 16.917288), rtol=0, atol=1e-5):
            raise ValueError(f"Unexpected nominal Q1 masses {self._total_mass.tolist()}")
        friction, _, _ = rigid_body_material_bindings(self.robot, slice(None), self._manager.backend.model)
        self._shape_friction = wp.to_torch(friction)

        if self._enabled:
            data = self.robot.data
            self._mass = data.body_mass.torch.clone()
            self._inertia = data.body_inertia.torch.clone()
            self._com = data.body_com_pos_b.torch[:, self._pelvis].clone()
            self._com_range = torch.tensor([0.008, 0.008, 0.005], device=self._device)
            act = self.robot.actuators["body"]
            self._kp = act.stiffness.clone()
            self._kd = act.damping.clone()
            self._limit = act.actuator_effort_limit.clone()
            self._reset_rng = torch.Generator(device=self._device).manual_seed(env.cfg.seed)
            self._push_rng = torch.Generator(device=self._device).manual_seed(env.cfg.seed + 1)
            self._next_push = torch.full((self.robot.num_instances,), torch.iinfo(torch.long).max,
                                         dtype=torch.long, device=self._device)
            self._end_push = torch.zeros_like(self._next_push)
            self._pushing = torch.zeros_like(self._next_push, dtype=torch.bool)

    @property
    def mass(self) -> torch.Tensor:
        """Total link mass in kg, read from Newton for each environment."""
        return self.robot.data.body_mass.torch.sum(dim=1)

    @property
    def friction(self) -> torch.Tensor:
        """Sliding friction read from the robot's colliders, uniform within each robot."""
        return self._shape_friction[:, 0]

    def reset(self, ids: torch.Tensor) -> None:
        """Resample the specified worlds from nominal values and clear their impulses."""
        if not self._enabled or ids.numel() == 0:
            return
        ids = ids.to(device=self._device, dtype=torch.long)
        count = ids.numel()

        def uniform(low, high, *shape):
            return torch.empty((count, *shape), device=self._device).uniform_(low, high, generator=self._reset_rng)

        scale = uniform(13.92, 19.92) / self._total_mass[ids]
        self.robot.set_masses_index(masses=self._mass[ids] * scale[:, None], env_ids=ids)
        self.robot.set_inertias_index(inertias=self._inertia[ids] * scale[:, None, None], env_ids=ids)
        com = self._com[ids] + uniform(-1., 1., 1, 3) * self._com_range
        self.robot.set_coms_index(coms=com, body_ids=self._pelvis, env_ids=ids)

        act = self.robot.actuators["body"]
        joints = self.robot.num_joints
        act.stiffness[ids] = self._kp[ids] * uniform(.8, 1.2, joints)
        act.damping[ids] = self._kd[ids] * uniform(.8, 1.2, joints)
        limit = self._limit[ids] * uniform(.75, 1., joints)
        act.actuator_effort_limit[ids] = limit
        self.robot.write_joint_effort_limit_to_sim_index(limits=limit, env_ids=ids)

        self._shape_friction[ids] = uniform(.3, 1.5, 1)
        self._manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        self.robot.permanent_wrench_composer.reset(env_ids=ids)
        self._next_push[ids] = self._push_interval(count)
        self._end_push[ids] = 0
        self._pushing[ids] = False

    def _push_interval(self, count: int) -> torch.Tensor:
        return torch.randint(90, 201, (count,), device=self._device, generator=self._push_rng)

    def push(self, ticks: torch.Tensor) -> None:
        """Advance pushes using episode control ticks, before writing data to physics."""
        if not self._enabled:
            return
        composer = self.robot.permanent_wrench_composer
        done = torch.where(self._pushing & (ticks >= self._end_push))[0]
        if done.numel():
            composer.reset(env_ids=done)
            self._pushing[done] = False

        start = torch.where(ticks >= self._next_push)[0]
        count = start.numel()
        if count:
            angle = torch.rand((count,), device=self._device, generator=self._push_rng) * tau
            magnitude = torch.empty_like(angle).uniform_(8., 24., generator=self._push_rng)
            force = torch.stack((magnitude * angle.cos(), magnitude * angle.sin(), torch.zeros_like(angle)), dim=-1)
            composer.set_forces_and_torques_index(
                forces=force[:, None, :], body_ids=self._pelvis, env_ids=start, is_global=True,
            )
            self._pushing[start] = True
            self._end_push[start] = ticks[start] + 4
            self._next_push[start] = ticks[start] + self._push_interval(count)
