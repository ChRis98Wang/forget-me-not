"""Gymnasium registration & launcher for LoNG-Toy-T1-v0."""

from __future__ import annotations

from contextlib import contextmanager
from importlib.util import find_spec
from typing import Any, Iterator

TOY_TASK_ID = "LoNG-Toy-T1-v0"

if find_spec("gymnasium") is not None:
    import gymnasium as gym

    if TOY_TASK_ID not in gym.registry:
        gym.register(
            id=TOY_TASK_ID,
            entry_point="isaaclab.envs:ManagerBasedRLEnv",
            disable_env_checker=True,
            kwargs={"env_cfg_entry_point": f"{__name__.rsplit('.', 1)[0]}.toy_env_cfg:T1ToyEnvCfg"},
        )


def make_toy_env_cfg(settings: dict[str, Any], seed: int) -> Any:
    from .toy_env_cfg import T1ToyEnvCfg

    cfg = T1ToyEnvCfg()
    cfg.seed = int(seed)
    cfg.sim.device = settings.get("train", {}).get("device", "cuda:0")
    cfg.scene.num_envs = int(settings.get("train", {}).get("num_envs", 1024))
    cfg.scene_name = settings.get("scene", {}).get("name", "curriculum")
    cfg.layout_seed = int(settings.get("scene", {}).get("layout_seed", seed))
    cfg.toy_start_level = int(settings.get("curriculum", {}).get("start_level", 0))
    cfg.progressive_dr = bool(settings.get("domain_randomization", {}).get("progressive_dr", True))
    cfg.terminate_on_toy_contact = bool(settings.get("reward", {}).get("terminate_on_toy_contact", False))
    cfg.route_guard_enabled = bool(settings.get("reward", {}).get("route_guard_enabled", True))
    grid_cfg = settings.get("grid", {})
    cfg.grid_resolution_m = float(grid_cfg.get("resolution_m", 0.03))
    cfg.grid_x_bounds_m = tuple(float(v) for v in grid_cfg.get("x_bounds_m", (-0.36, 0.84)))
    cfg.grid_y_bounds_m = tuple(float(v) for v in grid_cfg.get("y_bounds_m", (-0.45, 0.45)))
    dec_cfg = settings.get("decoder", {})
    cfg.decoder_edge_threshold_m = float(dec_cfg.get("edge_threshold_m", 0.015))
    cfg.decoder_hazard_threshold_m = float(dec_cfg.get("hazard_threshold_m", 0.030))
    return cfg


@contextmanager
def launch_toy(settings: dict[str, Any], seed: int) -> Iterator[Any]:
    import gymnasium as gym
    from isaaclab.app import launch_simulation

    cfg = make_toy_env_cfg(settings, seed)
    with launch_simulation(cfg=cfg, launcher_args={"device": cfg.sim.device, "device_explicit": True}):
        env = gym.make(TOY_TASK_ID, cfg=cfg)
        try:
            yield env.unwrapped
        finally:
            env.close()
