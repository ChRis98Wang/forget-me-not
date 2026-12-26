"""Episode diagnostics, training-only terrain labels, and task curricula."""

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from q1_core.course import landing_fraction
from q1_core.registry import DEFAULT_TASK, INPUT_VERSION, task_spec


LEGACY_TASK = DEFAULT_TASK["fmn"]
SEED_NAMESPACE = int.from_bytes(b"FMN1", "little")
SEED_STREAMS = {"train": 0, "eval": 1, "smoke": 2}
TERRAIN_OFFSETS = np.stack(np.meshgrid(np.linspace(-0.9, 0.9, 9), np.linspace(-0.4, 0.4, 5)), axis=-1).reshape(-1, 2)
TERRAIN_DIM = len(TERRAIN_OFFSETS)


def episode_seed(root_seed: int, task_id: str, level: int, episode: int, *, stream: str) -> int:
    """Derive a reproducible seed from the task and absolute episode index."""
    if task_id == LEGACY_TASK and stream in ("eval", "smoke"):
        return root_seed + episode
    subject = tuple(task_id.encode("ascii"))
    key = (SEED_NAMESPACE, SEED_STREAMS[stream], level, len(subject), *subject, episode)
    sequence = np.random.SeedSequence(root_seed, spawn_key=key)
    return int(sequence.generate_state(1, dtype=np.uint64)[0])


def terrain_target(env) -> np.ndarray:
    """Base-local height supervision for the FMN readout, used during training."""
    x, y, z, yaw = env.pose
    c, s = np.cos(yaw), np.sin(yaw)
    local_x, local_y = TERRAIN_OFFSETS.T
    heights = env.terrain.height(x + c * local_x - s * local_y, y + s * local_x + c * local_y)
    return np.asarray(np.clip(heights - z, -1.2, 0.5), dtype=np.float32)


def task_metadata(task_id: str) -> dict:
    return {"task_id": task_id, "task_input_version": INPUT_VERSION}


def task_status(info) -> dict:
    tracking = info["mode"] == "velocity" and not info["stand"]
    return {
        "mode": info["mode"],
        "stage": info["stage"],
        "termination": info["termination"],
        "route_progress": None if tracking else float(info["route_progress"]),
        "command_progress": float(info["route_progress"]) if tracking else None,
        "goal_error_m": None if tracking else float(info["goal_error_m"]),
        "gates_passed": int(info["gates_passed"]), "gates_total": int(info["gates_total"]),
        "collisions": int(info["collisions"]),
        "gait_cycles": [int(count) for count in info["gait_cycles"]],
        "mid_stop": bool(info["mid_stop"]),
        "platform_height_m": float(info["platform_height"]),
        "peak_height_m": float(info["peak_height_m"]),
        "on_platform": bool(info["on_platform"]),
        "platform_reached": bool(info["platform_reached"]),
        "top_hold_steps": int(info["top_hold"]),
        "support_assists": int(info["support_assists"]),
        "tracking_score": float(info["tracking_score"]),
        "moves": {name: float(value) for name, value in info["moves"].items()},
        "settled": bool(info["settled"]),
    }


def landing_support(env, info) -> list[float]:
    """Estimate support under each touchdown for diagnostic reporting."""
    return [landing_fraction(env.terrain, info, foot) for foot in np.flatnonzero(info["touchdown"])]


@dataclass
class EpisodeStats:
    level: int
    stand: bool
    task_id: str
    episode_index: int = 0
    episode_seed: int | None = None
    steps: int = 0
    total_reward: float = 0.0
    task_reward: float = 0.0
    distance: float = 0.0
    outbound_reached: bool = False
    return_steps: int = 0
    return_blind_steps: int = 0
    double_support_steps: int = 0
    touchdowns: int = 0
    supported_touchdowns: int = 0
    landing_support_sum: float = 0.0
    max_age_s: float = 0.0
    memory_recent_peak: int = 0
    memory_long_peak: int = 0
    observed_frames: int = 0
    gait_metrics: dict[str, float] = field(default_factory=dict)
    task_metrics: dict[str, float] = field(default_factory=dict)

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
        fractions = landing_support(env, info)
        self.touchdowns += len(fractions)
        self.supported_touchdowns += sum(area >= 1 - 1e-5 for area in fractions)
        self.landing_support_sum += sum(fractions)
        for name, value in info["metrics"].items():
            self.gait_metrics[name] = self.gait_metrics.get(name, 0.0) + float(value)
        for name, value in info["task_metrics"].items():
            self.task_metrics[name] = self.task_metrics.get(name, 0.0) + float(value)
        self.task_reward += float(info["task_reward"])
        self.observed_frames += int(actor_output.decision.captured)

        reward = float(base_reward)
        if self.task_id == LEGACY_TASK and not self.stand:
            # Legacy progress is local to the previous onboard goal direction.
            goal = np.asarray(prior_obs["goal"])
            moving = np.linalg.norm(prior_obs["command"][:2]) > 1e-5
            progress = float(np.dot(goal, delta) / max(1e-6, np.linalg.norm(goal))) if moving else 0.0
            reward += 0.6 * progress + 0.4 * first_arrival
        self.total_reward += reward
        return reward

    def observe_memory(self, actor_output, long_entries: int) -> None:
        valid = actor_output.state.memory.valid
        self.memory_recent_peak = max(self.memory_recent_peak, int(valid[long_entries:].sum()))
        self.memory_long_peak = max(self.memory_long_peak, int(valid[:long_entries].sum()))

    def summary(self, info, terminated: bool, truncated: bool) -> dict:
        success = bool(info["success"])
        return {
            **task_metadata(self.task_id),
            **task_status(info),
            "level": self.level,
            "episode_index": self.episode_index,
            "episode_seed": self.episode_seed,
            "stand": self.stand,
            "steps": self.steps,
            "reward": self.total_reward,
            "task_reward": self.task_reward,
            "distance_m": self.distance,
            "outbound_reached": self.outbound_reached,
            "return_steps": self.return_steps,
            "return_blind_steps": self.return_blind_steps,
            "task_success": success and not self.stand,
            "round_trip_success": success and self.task_id == LEGACY_TASK and self.outbound_reached and not self.stand,
            "stand_success": success and self.stand,
            "fell": bool(info["fell"]),
            "terminated": bool(terminated),
            "truncated": bool(truncated),
            "double_support_fraction": self.double_support_steps / max(1, self.steps),
            "touchdowns": self.touchdowns,
            "supported_touchdowns": self.supported_touchdowns,
            "mean_landing_support_fraction": self.landing_support_sum / self.touchdowns if self.touchdowns else None,
            "camera_frames": self.observed_frames,
            "max_sensor_age_s": self.max_age_s,
            "recent_memory_peak": self.memory_recent_peak,
            "long_memory_peak": self.memory_long_peak,
            "mean_gait_metrics": {name: value / max(1, self.steps) for name, value in self.gait_metrics.items()},
            "mean_task_metrics": {name: value / max(1, self.steps) for name, value in self.task_metrics.items()},
        }


class Curriculum:
    """Raise and lower task difficulty from completed non-stand episodes."""

    def __init__(self, level: int = 0, *, fixed: bool = False, window: int = 20, task_id: str | None = None):
        self.spec = task_spec("fmn", task_id)
        if level not in self.spec.levels:
            raise ValueError(f"FMN task {self.spec.id} supports levels {self.spec.levels}, got {level}")
        if window < 1:
            raise ValueError("FMN curriculum requires a positive window")
        self.level, self.fixed = level, fixed
        self.outcomes = deque(maxlen=window)

    def observe(self, outcome: dict) -> int:
        if (self.fixed or outcome["stand"] or outcome["level"] != self.level
                or outcome.get("task_id", self.spec.id) != self.spec.id):
            return self.level
        self.outcomes.append(bool(outcome.get("task_success", outcome.get("round_trip_success", False))))
        if len(self.outcomes) == self.outcomes.maxlen:
            rate = sum(self.outcomes) / len(self.outcomes)
            next_level = self.level + int(rate >= 0.75) - int(rate <= 0.25)
            next_level = min(self.spec.max_level, max(self.spec.levels[0], next_level))
            if next_level != self.level:
                self.level = next_level
                self.outcomes.clear()
        return self.level

    def state_dict(self) -> dict:
        return {"task_id": self.spec.id, "level": self.level, "fixed": self.fixed, "window": self.outcomes.maxlen,
                "outcomes": list(self.outcomes)}

    @classmethod
    def from_state_dict(cls, record: dict, *, task_id: str | None = None) -> "Curriculum":
        saved_task = record.get("task_id", task_id)
        if task_id is not None and saved_task != task_id:
            raise ValueError(f"FMN checkpoint task {task_id} does not match its curriculum task {saved_task}")
        curriculum = cls(record["level"], fixed=record["fixed"], window=record["window"], task_id=saved_task)
        curriculum.outcomes.extend(record["outcomes"])
        return curriculum
