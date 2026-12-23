"""Change the course only at episode boundaries, using completed round trips."""
from dataclasses import asdict, dataclass

import numpy as np

from .challenges import MAX_STAIR_LEVEL, STAIRS, TASKS as CHALLENGES, TOY_PREP, toy_count

CHALLENGE_PROMOTION = .65

# Stone curriculum only. Challenge levels use difficulty = level / 10.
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
    challenge: str | None = None
    arrivals: int = 0
    gentle_arrivals: int = 0
    last_arrival_rate: float | None = None
    last_gentle_rate: float | None = None
    toy_warmup: bool = False
    last_window_level: int | None = None
    level_floor: int | None = None
    precision_walk: bool = False
    walk_reward_v3: bool = False

    @property
    def min_level(self):
        if self.level_floor is not None:
            return self.level_floor
        if self.walk_reward_v3:
            return 0
        return min(TOY_PREP) if self.toy_warmup else 0

    @property
    def max_level(self):
        if self.precision_walk:
            return 9
        return MAX_STAIR_LEVEL if self.challenge in STAIRS else len(DIFFICULTIES) - 1

    def __post_init__(self):
        if self.walk_reward_v3 and not self.precision_walk:
            raise ValueError("V3 preparation requires precision walking")
        if self.precision_walk and (self.challenge != "toys" or self.min_level < (0 if self.walk_reward_v3 else 4)):
            raise ValueError("Precision walking needs toy levels from L4 (L0 for V3)")
        if self.challenge == "toys" and self.level in TOY_PREP:
            self.toy_warmup = True
        if self.toy_warmup and self.challenge != "toys":
            raise ValueError("Toy preparation requires the toy curriculum")
        if self.level_floor is not None and (
                self.challenge != "toys" or type(self.level_floor) is not int
                or not (min(TOY_PREP) if self.toy_warmup else 0) <= self.level_floor <= self.max_level):
            raise ValueError("Invalid toy level floor")
        if not self.min_level <= self.level <= self.max_level or self.window < 1:
            raise ValueError("Expected a valid starting level and positive episode window")
        if self.challenge is not None:
            if self.challenge not in CHALLENGES:
                raise ValueError(f"Unknown challenge {self.challenge}")
            self.stable = True
            # Older toy checkpoints could be promoted on arrivals alone.
            # Only retain a qualifying strict-success window on resume.
            if self.streak > 0 and (self.last_rate is None or self.last_rate < CHALLENGE_PROMOTION):
                self.streak = 0

    def apply(self, config):
        if self.challenge:
            config.update(terrain=self.challenge, difficulty=self.level / 10.)
            return
        difficulty = DIFFICULTIES[self.level]
        config.update(terrain="flat" if difficulty is None else "stones",
                      difficulty=difficulty or 0.)

    def record(self, completed, wins, arrived=None, gentle=None):
        self.wins += int(wins)
        self.attempts += int(completed)
        if self.challenge == "toys":
            self.arrivals += int(wins if arrived is None else arrived)
            self.gentle_arrivals += int(wins if gentle is None else gentle)
        if self.attempts < self.window:
            return
        # Count all simultaneous finishes before making a single decision.
        self.last_window_level = self.level
        self.last_rate = self.wins / self.attempts
        change = int(self.last_rate >= .65) - int(self.last_rate < .20)
        if self.stable:
            up = CHALLENGE_PROMOTION if self.challenge else (.90 if self.level == 0 else .80)
            demotion_rate = self.last_rate
            if self.challenge == "toys":
                # Warmup-enabled runs can step back to fewer toys even when
                # most robots finish dirty. Preserve legacy checkpoint behavior.
                self.last_arrival_rate = self.arrivals / self.attempts
                self.last_gentle_rate = self.gentle_arrivals / self.attempts
                if not self.toy_warmup:
                    demotion_rate = self.last_arrival_rate
                self.arrivals = self.gentle_arrivals = 0
            direction = int(self.last_rate >= up) - int(demotion_rate < .20)
            self.streak = self.streak + direction if direction*self.streak > 0 else direction
            change = direction if abs(self.streak) >= 2 else 0
            if change:
                self.streak = 0
        target = max(self.min_level, min(self.max_level, self.level + change))
        if target != self.level:
            self.generation += 1
            self.level = target
        self.wins = self.attempts = 0

    def state(self):
        result = asdict(self)
        if not self.walk_reward_v3:
            result.pop("walk_reward_v3")
        return result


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
        toy = self.config.get("terrain") == "toys"
        self.step_arrays(rewards, done, np.asarray([i["stage"] == "back" for i in infos]),
                         np.asarray([i["progress"] for i in infos]), np.asarray([i["success"] for i in infos]),
                         np.asarray([i["arrived"] for i in infos]) if toy else None,
                         np.asarray([i["gentle"] for i in infos]) if toy else None)

    def step_arrays(self, rewards, done, reverse, progress, wins, arrived=None, gentle=None):
        self.length += 1
        self.returns += rewards
        self.reversed |= reverse
        if not done.any():
            return
        arrived = wins if arrived is None else arrived
        gentle = wins if gentle is None else gentle
        ids = np.flatnonzero(done)
        for i in ids:
            self.finished.append((self.length[i], self.returns[i], self.reversed[i], progress[i],
                                  wins[i], arrived[i], gentle[i]))
        if self.course:
            current = ids[self.generation[ids] == self.course.generation]
            self.course.record(len(current), wins[current].sum(), arrived[current].sum(), gentle[current].sum())
            self.course.apply(self.config)
            self.generation[ids] = self.course.generation
        self.length[ids] = 0
        self.returns[ids] = 0.
        self.reversed[ids] = False

    def metrics(self):
        result = {}
        if self.finished:
            keys = ("episode_steps", "episode_return", "return_rate", "progress", "success_rate")
            if self.config.get("terrain") == "toys":
                keys += ("arrival_rate", "gentle_rate")
            result.update(zip(keys, np.mean(self.finished, axis=0).tolist()))
            self.finished.clear()
        if self.course:
            c = self.course
            result.update(level=c.level, window_episodes=c.attempts, window_wins=c.wins)
            if c.last_window_level is not None:
                result["last_window_level"] = c.last_window_level
            if c.last_rate is not None:
                result["last_window_rate"] = c.last_rate
            if c.challenge:
                result.update(promotion_threshold=CHALLENGE_PROMOTION, promotion_streak=max(c.streak, 0))
            if c.challenge in STAIRS:
                result["stair_height_cm"] = 2 + c.level
            if c.level_floor is not None:
                result["level_floor"] = c.level_floor
            if c.challenge == "toys":
                result.update(toy_count=toy_count(c.level), window_size=c.window,
                              window_arrivals=c.arrivals, window_gentle=c.gentle_arrivals)
                if c.precision_walk:
                    from .precision_terrain import V3_LEVELS
                    count, cap = V3_LEVELS[c.level]
                    result.update(toy_count=count, speed_cap_mps=min(cap, self.config["waypoint_forward_cap"]))
                    result.pop("return_rate", None)
                if c.last_arrival_rate is not None:
                    result.update(last_window_arrival_rate=c.last_arrival_rate,
                                  last_window_gentle_rate=c.last_gentle_rate)
        return result
