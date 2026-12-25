"""ManagerBasedRLEnvCfg for LoNG-Toy-T1-v0 (12-level dense toy course + FMN DR)."""

from __future__ import annotations

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from .t1_env_cfg import T1EnvCfg, T1SceneCfg, newton_physics, static_box
from .toy_camera import toy_ray_mesh_cfg
from .toy_world import MAX_TOY_BOXES, TOY_BUDGET_S, ToyFieldSpec, toy_courses
from .mdp import toy_curriculums, toy_events, toy_rewards, toy_terminations
from .mdp.commands import NavigationGoalCfg
from .mdp.toy_state import T1ToyState


@configclass
class T1ToySceneCfg(T1SceneCfg):
    def configure_course(self, scene_name: str, seed: int) -> None:
        spec = ToyFieldSpec()
        offsets, boxes, count = toy_courses(scene_name, seed, spec=spec, max_boxes=MAX_TOY_BOXES)
        self.env_spacing = spec.lane_spacing * count + 8.0
        self.floor.spawn.size = (23.0, spec.lane_spacing * count, 0.10)

        for key in list(vars(self).keys()):
            if key.startswith("Obstacle_"):
                delattr(self, key)

        for i in range(count):
            y_off = float(offsets[i])
            for j, box in enumerate(boxes[i]):
                cx, cy, hx, hy, top = [float(v) for v in box]
                if top <= 0.0:
                    continue
                name = f"Obstacle_{i}_{j}"
                setattr(
                    self,
                    name,
                    static_box(name, (cx, cy + y_off, 0.5 * top), (2.0 * hx, 2.0 * hy, top)),
                )


@configclass
class ToyCommandsCfg:
    goal: NavigationGoalCfg = NavigationGoalCfg()


@configclass
class ToyEventsCfg:
    reset_robot = EventTerm(func=toy_events.reset_toy_robot, mode="reset")
    push_robot = EventTerm(
        func=toy_events.apply_toy_push,
        mode="interval",
        interval_range_s=(3.0, 3.0),
    )


@configclass
class ToyRewardsCfg:
    stability = RewTerm(func=toy_rewards.toy_stability, weight=1.0)
    navigation = RewTerm(func=toy_rewards.toy_navigation, weight=1.0)


@configclass
class ToyTerminationsCfg:
    failure = DoneTerm(func=toy_terminations.toy_failure)
    success = DoneTerm(func=toy_terminations.toy_success, time_out=True)
    time_out = DoneTerm(func=toy_terminations.toy_time_out, time_out=True)


@configclass
class ToyCurriculumCfg:
    terrain_level = CurrTerm(func=toy_curriculums.toy_terrain_level)


@configclass
class T1ToyEnvCfg(T1EnvCfg):
    scene: T1ToySceneCfg = T1ToySceneCfg(num_envs=1024, env_spacing=200.0)
    commands: ToyCommandsCfg = ToyCommandsCfg()
    events: ToyEventsCfg = ToyEventsCfg()
    rewards: ToyRewardsCfg = ToyRewardsCfg()
    terminations: ToyTerminationsCfg = ToyTerminationsCfg()
    curriculum: ToyCurriculumCfg = ToyCurriculumCfg()

    episode_length_s: float = max(TOY_BUDGET_S.values())
    toy_start_level: int = 0
    progressive_dr: bool = True
    terminate_on_toy_contact: bool = False
    route_guard_enabled: bool = True
    grid_resolution_m: float = 0.03
    grid_x_bounds_m: tuple[float, float] = (-0.36, 0.84)
    grid_y_bounds_m: tuple[float, float] = (-0.45, 0.45)
    decoder_edge_threshold_m: float = 0.015
    decoder_hazard_threshold_m: float = 0.030
    state_cls: type = T1ToyState

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.backend == "newton_mjwarp":
            newton = newton_physics(cuda="cuda" in str(self.sim.device))
            newton.solver_cfg.njmax = 400
            self.sim.physics = newton
        self.scene.ray_mesh = toy_ray_mesh_cfg(
            scene_name=self.scene_name,
            layout_seed=self.layout_seed,
            max_boxes=MAX_TOY_BOXES,
        )
        self.scene.configure_course(self.scene_name, self.layout_seed)
