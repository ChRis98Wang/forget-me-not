"""12-level toy curriculum (4 -> 96 toys) with 2-consecutive-window gating."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..toy_world import TOY_COUNTS, TOY_SCENES
from .toy_dr import tier_for_toy_count


@dataclass
class ToyCurriculum:
    start_level: int = 0
    min_window_episodes: int = 2048
    consecutive_promote: int = 2
    consecutive_demote: int = 2
    demote_threshold: float = 0.20
    progressive_dr: bool = True

    level: int = field(init=False)
    _window_total: int = field(default=0, init=False)
    _window_reached: int = field(default=0, init=False)
    _window_light_touch: int = field(default=0, init=False)
    _promote_streak: int = field(default=0, init=False)
    _demote_streak: int = field(default=0, init=False)

    def __post_init__(self) -> None:
        self.level = max(0, min(len(TOY_COUNTS) - 1, int(self.start_level)))

    @property
    def toy_count(self) -> int:
        return TOY_COUNTS[self.level]

    @property
    def scene_name(self) -> str:
        return TOY_SCENES[self.level]

    def record(self, reached: bool, light_touch_ok: bool) -> int:
        self._window_total += 1
        if reached:
            self._window_reached += 1
        if light_touch_ok:
            self._window_light_touch += 1

        if self._window_total < self.min_window_episodes:
            return self.level

        reach_rate = self._window_reached / self._window_total
        lt_rate = self._window_light_touch / self._window_total
        tier = tier_for_toy_count(self.toy_count, progressive_dr=self.progressive_dr)

        if reach_rate >= tier.reach_target and lt_rate >= tier.light_touch_target:
            self._promote_streak += 1
            self._demote_streak = 0
            if self._promote_streak >= self.consecutive_promote:
                self.level = min(len(TOY_COUNTS) - 1, self.level + 1)
                self._promote_streak = 0
        elif lt_rate < self.demote_threshold:
            self._demote_streak += 1
            self._promote_streak = 0
            if self._demote_streak >= self.consecutive_demote:
                self.level = max(0, self.level - 1)
                self._demote_streak = 0
        else:
            self._promote_streak = 0
            self._demote_streak = 0

        self._window_total = 0
        self._window_reached = 0
        self._window_light_touch = 0
        return self.level


def toy_terrain_level(env: Any, env_ids: Any) -> float:
    from .state import task_state

    state = task_state(env)
    if getattr(state, "pending_transition", False):
        done_ids = env_ids[env.reset_buf[env_ids]]
        for idx in done_ids.tolist():
            reached = bool(state.arrived[idx].item())
            lt_ok = bool(state.light_touch_ok[idx].item())
            state.toy_curriculum.record(reached=reached, light_touch_ok=lt_ok)
    return float(state.toy_curriculum.level)
