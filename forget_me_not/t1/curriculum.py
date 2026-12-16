"""Change the course only at episode boundaries, using completed round trips."""
from dataclasses import asdict, dataclass

import numpy as np


# Level 0 is flat. Level 1 uses two broad lanes, level 10 the full course.
DIFFICULTIES = (None, 0., .10, .20, .30, .40, .55, .70, .80, .90, 1.)


@dataclass
class Curriculum:
    level: int = 0
    window: int = 64
    generation: int = 0
    attempts: int = 0
    wins: int = 0
    last_rate: float | None = None
    stable: bool = False
    streak: int = 0

    def __post_init__(self):
        if not 0 <= self.level < len(DIFFICULTIES) or self.window < 1:
            raise ValueError("Expected a valid starting level and positive episode window")

    def apply(self, config):
        difficulty = DIFFICULTIES[self.level]
        config.update(terrain="flat" if difficulty is None else "stones",
                      difficulty=difficulty or 0.)

    def record(self, completed, wins):
        self.wins += int(wins)
        self.attempts += int(completed)
        if self.attempts < self.window:
            return
        # Count all simultaneous finishes before making a single decision.
        self.last_rate = self.wins / self.attempts
        change = int(self.last_rate >= .65) - int(self.last_rate < .20)
        if self.stable:
            up = .90 if self.level == 0 else .80
            direction = int(self.last_rate >= up) - int(self.last_rate < .20)
            self.streak = self.streak + direction if direction*self.streak > 0 else direction
            change = direction if abs(self.streak) >= 2 else 0
            if change:
                self.streak = 0
        target = max(0, min(len(DIFFICULTIES) - 1, self.level + change))
        if target != self.level:
            self.generation += 1
            self.level = target
        self.wins = self.attempts = 0

    def state(self):
        return asdict(self)


class EpisodeTracker:
    """Per-env totals persist across PPO rollouts, but not a training restart."""

    def __init__(self, count, config, course=None):
        self.config, self.course = config, course
        self.generation = np.full(count, course.generation if course else 0)
        self.length = np.zeros(count, dtype=np.int64)
        self.returns = np.zeros(count, dtype=np.float64)
        self.reversed = np.zeros(count, dtype=bool)
        self.finished = []

    def step(self, rewards, done, infos):
        self.step_arrays(rewards, done, np.asarray([i["stage"] == "back" for i in infos]),
                         np.asarray([i["progress"] for i in infos]), np.asarray([i["success"] for i in infos]))

    def step_arrays(self, rewards, done, reverse, progress, wins):
        self.length += 1
        self.returns += rewards
        self.reversed |= reverse
        if not done.any():
            return
        ids = np.flatnonzero(done)
        for i in ids:
            self.finished.append((self.length[i], self.returns[i], self.reversed[i], progress[i], wins[i]))
        if self.course:
            current = ids[self.generation[ids] == self.course.generation]
            self.course.record(len(current), wins[current].sum())
            self.course.apply(self.config)
            self.generation[ids] = self.course.generation
        self.length[ids] = 0
        self.returns[ids] = 0.
        self.reversed[ids] = False

    def metrics(self):
        result = {}
        if self.finished:
            keys = ("episode_steps", "episode_return", "return_rate", "progress", "success_rate")
            result.update(zip(keys, np.mean(self.finished, axis=0).tolist()))
            self.finished.clear()
        if self.course:
            c = self.course
            result.update(level=c.level, window_episodes=c.attempts, window_wins=c.wins)
            if c.last_rate is not None:
                result["last_window_rate"] = c.last_rate
        return result
