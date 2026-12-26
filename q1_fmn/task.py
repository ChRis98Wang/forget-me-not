"""Round-trip shaping, training-only terrain labels, and curriculum statistics."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from q1_core.contract import SOLE_CENTER, SOLE_POINTS
from q1_core.course import support_fraction


LEVELS = (0, 1, 2, 3)
TERRAIN_OFFSETS = np.stack(np.meshgrid(np.linspace(-0.9, 0.9, 9), np.linspace(-0.4, 0.4, 5)), axis=-1).reshape(-1, 2)
TERRAIN_DIM = len(TERRAIN_OFFSETS)
SOLE_OFFSETS = SOLE_POINTS - SOLE_CENTER


def terrain_target(env) -> np.ndarray:
    """Base-local height supervision for the FMN readout, used during training."""
    x, y, z, yaw = env.pose
    c, s = np.cos(yaw), np.sin(yaw)
    local_x, local_y = TERRAIN_OFFSETS.T
    heights = env.terrain.height(x + c * local_x - s * local_y, y + s * local_x + c * local_y)
    return np.asarray(np.clip(heights - z, -1.2, 0.5), dtype=np.float32)


def supported_landing(env, info) -> tuple[int, int]:
    """Count touchdowns and those fully supported across the Q1 sole footprint."""
    touched = np.asarray(info["touchdown"], dtype=bool)
    supported = 0
    for foot in np.flatnonzero(touched):
        center = info["landing_world"][foot]
        rotation = info["landing_rotation"][foot]
        footprint = center + SOLE_OFFSETS @ rotation.T
        height = float(env.terrain.height(*center[:2]))
        supported += int(support_fraction(env.terrain, footprint[:, :2], height) >= 1 - 1e-5)
    return int(touched.sum()), supported


@dataclass
class RoundTrip:
    level: int
    stand: bool
    steps: int = 0
    total_reward: float = 0.0
    distance: float = 0.0
    outbound_reached: bool = False
    return_steps: int = 0
    return_blind_steps: int = 0
    double_support_steps: int = 0
    touchdowns: int = 0
    supported_touchdowns: int = 0
    max_age_s: float = 0.0
    memory_recent_peak: int = 0
    memory_long_peak: int = 0
    observed_frames: int = 0
    gait_metrics: dict[str, float] = field(default_factory=dict)

    def step(self, env, prior_obs, obs, base_reward: float, info, actor_output) -> float:
        self.steps += 1
        now_returning = bool(info["returning"])
        actual_arrival = bool(info["outbound_reached"])
        first_arrival = actual_arrival and not self.outbound_reached
        self.outbound_reached |= actual_arrival
        self.return_steps += int(now_returning)
        self.return_blind_steps += int(now_returning and not obs["valid"][0] and not obs["depth"].any())
        self.double_support_steps += int(info["double_support"])
        self.max_age_s = max(self.max_age_s, float(obs["age"][0]))
        delta = np.asarray(info["delta"][:2])
        self.distance += float(np.linalg.norm(delta))
        landings, supported = supported_landing(env, info)
        self.touchdowns += landings
        self.supported_touchdowns += supported
        for name, value in info["metrics"].items():
            self.gait_metrics[name] = self.gait_metrics.get(name, 0.0) + float(value)
        self.observed_frames += int(actor_output.decision.captured)

        # Velocity and progress are local to the previous onboard goal direction.
        goal = np.asarray(prior_obs["goal"])
        moving = np.linalg.norm(prior_obs["command"][:2]) > 1e-5
        progress = float(np.dot(goal, delta) / max(1e-6, np.linalg.norm(goal))) if moving else 0.0
        shaping = 0.6 * progress + 0.4 * first_arrival - 0.10 * (landings - supported)
        reward = float(base_reward) + (0.0 if self.stand else shaping)
        self.total_reward += reward
        return reward

    def observe_memory(self, actor_output, long_entries: int) -> None:
        valid = actor_output.state.memory.valid
        self.memory_recent_peak = max(self.memory_recent_peak, int(valid[long_entries:].sum()))
        self.memory_long_peak = max(self.memory_long_peak, int(valid[:long_entries].sum()))

    def summary(self, info, terminated: bool, truncated: bool) -> dict:
        return {
            "level": self.level,
            "stand": self.stand,
            "steps": self.steps,
            "reward": self.total_reward,
            "distance_m": self.distance,
            "outbound_reached": self.outbound_reached,
            "return_steps": self.return_steps,
            "return_blind_steps": self.return_blind_steps,
            "round_trip_success": bool(info["success"]) and self.outbound_reached and not self.stand,
            "stand_success": bool(info["success"]) and self.stand,
            "goal_error_m": float(info["goal_error_m"]),
            "fell": bool(info["fell"]),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "double_support_fraction": self.double_support_steps / max(1, self.steps),
            "touchdowns": self.touchdowns,
            "supported_touchdowns": self.supported_touchdowns,
            "camera_frames": self.observed_frames,
            "max_sensor_age_s": self.max_age_s,
            "recent_memory_peak": self.memory_recent_peak,
            "long_memory_peak": self.memory_long_peak,
            "mean_gait_metrics": {name: value / max(1, self.steps) for name, value in self.gait_metrics.items()},
        }


class Curriculum:
    """Raise and lower course difficulty from full non-stand round trips."""

    def __init__(self, level: int = 0, *, fixed: bool = False, window: int = 20):
        if level not in LEVELS or window < 1:
            raise ValueError("FMN curriculum requires a valid level and positive window")
        self.level, self.fixed = level, fixed
        self.outcomes = deque(maxlen=window)

    def observe(self, outcome: dict) -> int:
        if self.fixed or outcome["stand"] or outcome["level"] != self.level:
            return self.level
        self.outcomes.append(bool(outcome["round_trip_success"]))
        if len(self.outcomes) == self.outcomes.maxlen:
            rate = sum(self.outcomes) / len(self.outcomes)
            next_level = self.level + int(rate >= 0.75) - int(rate <= 0.25)
            next_level = min(LEVELS[-1], max(LEVELS[0], next_level))
            if next_level != self.level:
                self.level = next_level
                self.outcomes.clear()
        return self.level

    def state_dict(self) -> dict:
        return {"level": self.level, "fixed": self.fixed, "window": self.outcomes.maxlen,
                "outcomes": list(self.outcomes)}

    @classmethod
    def from_state_dict(cls, record: dict) -> "Curriculum":
        curriculum = cls(record["level"], fixed=record["fixed"], window=record["window"])
        curriculum.outcomes.extend(record["outcomes"])
        return curriculum
