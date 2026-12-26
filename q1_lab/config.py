"""Isaac Lab 3.1 + Newton, without Kit or an external simulation loop."""
import os
from dataclasses import asdict
from pathlib import Path

import torch
import isaaclab.sim as sim
from isaaclab.sim.spawners.materials.physics_materials_cfg import UsdPhysicsRigidBodyMaterialCfg
from isaaclab.assets import AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import (CurriculumTermCfg, EventTermCfg, ObservationGroupCfg,
                               ObservationTermCfg, RewardTermCfg, TerminationTermCfg)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sensors.ray_caster.patterns.patterns_cfg import PatternBaseCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg
from isaaclab_newton.sensors.ray_caster import NewtonRaycastSensorCfg

from q1_core.contract import ACTOR_SHAPES, Camera
from q1_core.registry import task_spec
from . import mdp
from .family import FAMILY
from .robot import robot_cfg
from .terrain import lanes, solids


def pinhole(cfg, device):
    camera = Camera(**cfg.calibration)
    rays = torch.as_tensor(camera.rays(), dtype=torch.float32, device=device).reshape(-1, 3)
    origins = torch.empty_like(rays)
    origins[:] = rays.new_tensor(camera.offset)
    return origins, torch.nn.functional.normalize(rays, dim=-1)


@configclass
class ToFPattern(PatternBaseCfg):
    func = pinhole
    calibration: dict = {}


@configclass
class Q1Scene(InteractiveSceneCfg):
    robot: object = None
    contact: object = None
    tof: object = None


@configclass
class Actions:
    body: mdp.PositionCfg = mdp.PositionCfg()


@configclass
class Commands:
    route: mdp.RouteCfg = mdp.RouteCfg()


@configclass
class Q1Cfg(ManagerBasedRLEnvCfg):
    task_id: str = ""
    model_path: str = ""
    calibration: dict = {}
    layout_seed: int = 42
    level: int = -1
    variants: int = 1
    split: int = 0
    dr: bool = True


def group(name, keys):
    cfg = ObservationGroupCfg(concatenate_terms=False, enable_corruption=False)
    for key in keys:
        setattr(cfg, key, ObservationTermCfg(func=mdp.observe, params=dict(group=name, key=key)))
    return cfg


def build(task, *, model_path=None, num_envs=16, device="cuda:0", seed=42, level=-1,
          variants=2, dr=True, split=0, camera=None, max_steps=None, cache_dir=None):
    spec = task_spec(FAMILY, task)
    model_path = model_path or os.environ.get("Q1_MODEL")
    if not model_path:
        raise ValueError("Set Q1_MODEL or pass --model for the external Q1 V3 XML")
    if (level != -1 and level not in spec.levels) or min(variants, num_envs) <= 0:
        raise ValueError("invalid level, number of variants or world count")
    if max_steps is None:
        max_steps = 2400 if FAMILY == "fmn" else (1200 if task == "legacy" else 2000)
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    camera = camera or Camera()
    courses = lanes(spec, seed, level, variants, split)
    # Populate ten contact samples per action. Lazy reads would only push one
    # 50 Hz sample per step into the history. ToF has a separate 100 ms clock.
    scene = Q1Scene(num_envs=num_envs, env_spacing=10. * len(courses) + 16., lazy_sensor_update=False)
    scene.robot = robot_cfg(model_path, cache_dir or Path.home() / ".cache" / "q1-lab")
    scene.contact = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/[^/]*", update_period=0., history_length=10)
    scene.tof = NewtonRaycastSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/pelvis", update_period=.1,
        ray_alignment="base", max_distance=camera.far * float((camera.rays()**2).sum(-1).max()**.5),
        pattern_cfg=ToFPattern(func=pinhole, calibration=asdict(camera)))
    for i, course in enumerate(courses):
        for j, (pos, size, rot) in enumerate(solids(course)):
            name = f"Ground_{i}_{j}"
            setattr(scene, name, AssetBaseCfg(
                prim_path="{ENV_REGEX_NS}/" + name,
                spawn=sim.CuboidCfg(size=tuple(map(float, size)), collision_props=sim.UsdPhysicsCollisionCfg(),
                    physics_material=UsdPhysicsRigidBodyMaterialCfg(static_friction=.3, dynamic_friction=.3)),
                init_state=AssetBaseCfg.InitialStateCfg(pos=tuple(map(float, pos)), rot=tuple(map(float, rot)))))
    physics = NewtonCfg(use_cuda_graph=str(device).startswith("cuda"),
                        solver_cfg=MJWarpSolverCfg(integrator="implicitfast", iterations=20,
                              ls_iterations=30, cone="elliptic", njmax=400, use_mujoco_contacts=True))
    # Keep Isaac Lab IdealPD inside the manager's ten-step loop. With native
    # Newton actuator fusion, one step advances ten solves but only publishes
    # contact once, hiding brief impacts between control ticks.
    return Q1Cfg(
        scene=scene, seed=seed, layout_seed=seed, task_id=task, level=level, variants=variants, dr=dr, split=split,
        model_path=str(model_path), calibration=asdict(camera), decimation=10, compute_final_obs=True,
        episode_length_s=.02 * max_steps, sim=sim.SimulationCfg(
            use_newton_actuators=False, dt=.002, render_interval=10, device=device, physics=physics),
        commands=Commands(), actions=Actions(),
        events={"place":EventTermCfg(func=mdp.place, mode="reset")},
        curriculum={"difficulty":CurriculumTermCfg(func=mdp.difficulty)},
        observations={"policy":group("policy", ACTOR_SHAPES),
                      "critic":group("critic", mdp.CRITIC_SHAPES)},
        rewards={"stability":RewardTermCfg(func=mdp.stability, weight=1.),
                 "navigation":RewardTermCfg(func=mdp.navigation, weight=1.)},
        terminations={"failure":TerminationTermCfg(func=mdp.failure),
                      "success":TerminationTermCfg(func=mdp.success),
                      "horizon":TerminationTermCfg(func=mdp.timeout, time_out=True)})
