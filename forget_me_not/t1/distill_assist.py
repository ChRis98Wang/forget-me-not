"""Optional, training-only teacher demonstrations after repeated precision misses."""
from dataclasses import dataclass


# Time is measured in control steps per lane, independent of rollout size.
PLATEAU_WINDOWS = 3
MIN_DEMOS = 64
MIN_ADVANTAGE = .10
PEAK_BETA = .25
HOLD_STEPS = 800
BOOST_STEPS = 1600
REST_STEPS = 3200


@dataclass
class PlateauAssist:
    """Observe closed student windows. Never add demonstrations to course scores."""

    misses: int = 0
    boost_left: int = 0
    rest_left: int = 0
    episodes: int = 0
    goals: int = 0
    gentle: int = 0
    skip_window: bool = False

    def __post_init__(self):
        if (not 0 <= self.gentle <= self.goals <= self.episodes
                or not 0 <= self.misses < PLATEAU_WINDOWS
                or not 0 <= self.boost_left <= BOOST_STEPS
                or not 0 <= self.rest_left <= REST_STEPS):
            raise ValueError("Invalid saved plateau assistance state")

    @property
    def probability(self):
        return PEAK_BETA * min(1., self.boost_left / (BOOST_STEPS - HOLD_STEPS))

    def advance(self, window, demos, steps, base_beta):
        """Called after Course.advance. A new beta only affects later episode resets."""
        current = self.probability
        blocked = self.boost_left or self.rest_left or base_beta > 0
        consumed = min(steps, self.boost_left)
        self.boost_left -= consumed
        self.rest_left = max(0, self.rest_left - (steps - consumed))
        fault = demos["faults"] or window["window_faults"]
        self.skip_window |= bool(blocked or fault)
        if fault:
            self.boost_left = 0
        self.episodes += demos["episodes"]
        self.goals += demos["goals"]
        self.gentle += demos["gentle_goals"]
        teacher_gentle = self.gentle / self.episodes if self.episodes else None
        stats = dict(plateau_probability=current, plateau_teacher_episodes=self.episodes,
                     plateau_teacher_gentle_rate=teacher_gentle)
        trigger = False
        decision = window["course_decision"]
        if decision != "collect":
            target = window["course_gentle_min"]
            qualified = (not self.skip_window and decision == "hold"
                         and window["window_goal_rate"] >= window["course_goal_min"]
                         and window["window_gentle_rate"] < target
                         and self.episodes >= MIN_DEMOS
                         and self.goals / self.episodes >= window["course_goal_min"]
                         and teacher_gentle >= max(target, window["window_gentle_rate"] + MIN_ADVANTAGE))
            self.misses = self.misses + 1 if qualified else 0
            if self.misses == PLATEAU_WINDOWS:
                trigger = True
                self.misses = 0
                self.boost_left, self.rest_left = BOOST_STEPS, REST_STEPS
            if decision in ("pass", "promote", "complete"):
                self.boost_left = 0
            if decision in ("promote", "complete"):
                self.rest_left = 0
            self.episodes = self.goals = self.gentle = 0
            self.skip_window = False
        stats.update(plateau_boost_started=trigger, plateau_misses=self.misses,
                     plateau_steps_left=self.boost_left, plateau_cooldown_left=self.rest_left)
        return stats


def configure(args, course, checkpoint, ppo):
    """Store the sampling schedule only in latest.pt, separate from policy arguments."""
    state = checkpoint.get("plateau_assist") if args.resume else None
    if args.plateau_assist is False or (args.plateau_assist is None and state is None):
        return None
    if course is None or ppo is not None or args.eval:
        raise ValueError("--plateau-assist requires a distillation course, without PPO")
    if args.num_envs < 2 or round(args.num_envs * args.demo_fraction) < 1:
        raise ValueError("--plateau-assist needs fixed demonstration lanes and a student lane")
    # If an existing run opts in partway through a window, there are no matched
    # teacher counts for its earlier rollouts. Keep that student window intact.
    return PlateauAssist(**state) if state is not None else PlateauAssist(skip_window=bool(course.episodes))
