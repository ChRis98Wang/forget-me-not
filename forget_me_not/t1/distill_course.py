"""Progression for the single-traverse Toy student, independent of teacher level."""
from dataclasses import dataclass, field
import json

# Keep the original L10=96 mapping for old checkpoints. The separate FMN
# out-and-back task also uses it and must not inherit this curriculum.
LEGACY_LEVELS = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 96)
LEVELS = (*LEGACY_LEVELS[:-1], 80, 96)
WINDOW = 2048
GOAL_PERCENT = 80
GENTLE_PERCENT = 65
STREAK = 2
BOOST_ITERS = 50


def gait_name(speed, recorded=None):
    """Prefer the saved gait. Only pre-gait students used disjoint speed ranges."""
    if type(speed) not in (float, int) or not 0 < speed <= 1.:
        raise ValueError("Expected a numeric teacher speed")
    if recorded is not None:
        if recorded not in ("cat-smooth", "trot-precision"):
            raise ValueError("Expected Cat or precision Trot")
        return recorded
    return "trot-precision" if speed > .5 else "cat-smooth"


def episode_seconds(toys, progressive):
    """Physical scene deadline, including the last control tick at the line."""
    if not progressive or toys > 32:
        return 18
    return 22 if toys <= 12 else 20


def domain_mix(toys, progressive):
    """Probabilities at episode reset, never scale sensor readings mid-stride."""
    if not progressive or toys >= 64:
        return .75, .70
    if toys <= 8:
        return .20, .30
    if toys <= 20:
        return .40, .50
    return .60, .70


def gate_band(toys):
    """Nominal targets and absolute floors under weak teacher performance."""
    if toys <= 8:
        return (.75, .50), (.65, .40)
    if toys <= 20:
        return (.75, .45), (.65, .35)
    if toys <= 32:
        return (.70, .40), (.60, .30)
    return (.65, .35), (.55, .25)


@dataclass
class Course:
    level: int = 0
    episodes: int = 0
    goals: int = 0
    gentle_goals: int = 0
    faults: int = 0
    streak: int = 0
    layout: int = 0
    layout_steps: int = 0
    promoted_at: int = 0
    references: dict = field(default_factory=dict)
    levels: tuple = LEGACY_LEVELS
    rejected_references: dict = field(default_factory=dict)
    adaptive: bool = False
    progressive_dr: bool = False
    # Checkpoints predating the deadline schedule always used 18 s / zero lead.
    progressive_timeout: bool = False
    finish_lead_m: float = 0.
    fan_fov_deg: int = 60
    toy_shapes: str = "classic"
    contact_cone: str = "pyramidal"

    def __post_init__(self):
        self.levels = tuple(self.levels)
        if self.levels not in (LEGACY_LEVELS, LEVELS, LEVELS[:-1]):
            raise ValueError("Unknown student curriculum levels")
        if self.contact_cone not in ("pyramidal", "elliptic"):
            raise ValueError("Unknown student course contact cone")
        if not (0 <= self.level < len(self.levels) and 0 <= self.streak < STREAK
                and 0 <= self.gentle_goals <= self.goals <= self.episodes < WINDOW
                and 0 <= self.faults <= self.episodes
                and min(self.layout, self.layout_steps, self.promoted_at) >= 0):
            raise ValueError("Invalid saved student curriculum")

    @property
    def toys(self):
        return self.levels[self.level]

    @classmethod
    def start(cls, max_toys, *, adaptive=False, progressive_dr=False,
              progressive_timeout=False, finish_lead_m=0., fan_fov_deg=60, toy_shapes="classic",
              contact_cone="pyramidal"):
        if max_toys not in (80, 96):
            raise ValueError("Expected a student course ending at 80 or 96")
        return cls(levels=LEVELS[:LEVELS.index(max_toys) + 1], adaptive=adaptive,
                   progressive_dr=progressive_dr, progressive_timeout=progressive_timeout,
                   finish_lead_m=finish_lead_m, fan_fov_deg=fan_fov_deg, toy_shapes=toy_shapes,
                   contact_cone=contact_cone)

    def check_protocol(self, report):
        """Never combine legacy, strict and relaxed teacher reference budgets."""
        if report.get("contact_cone", "pyramidal") != self.contact_cone:
            raise ValueError("Teacher evaluation contact cone differs from this course")
        if (report.get("episode_seconds", 18) != episode_seconds(report["toys"], self.progressive_timeout)
                or report.get("finish_lead_m", 0.) != self.finish_lead_m
                or report.get("fan_fov_deg", 60) != self.fan_fov_deg
                or report.get("toy_shapes", "classic") != self.toy_shapes):
            raise ValueError("Teacher evaluation deadline, waypoint, fan angle or toy shapes differ from this course")

    @property
    def first_reference(self):
        return 4 if self.adaptive else 24

    def add_reference(self, path, teacher_sha):
        """Accept a matched frozen-teacher evaluation before starting this level."""
        report = json.loads(path.read_text())
        toys = report.get("toys")
        if (report.get("task") != "toys-distill" or report.get("mode") != "teacher"
                or report.get("dr") != "deploy" or toys not in self.levels or toys < self.first_reference
                or report.get("physics_full_probability", .75) != domain_mix(toys, self.progressive_dr)[0]):
            raise ValueError("Expected a deploy teacher evaluation matching this student level and physics mix")
        self.check_protocol(report)
        matches = [r for r in report["results"] if r["sha256"] == teacher_sha]
        if len(matches) != 1:
            raise ValueError("Evaluation must contain the frozen teacher exactly once")
        result = matches[0]["summary"]
        n, g, q = result["episodes"], result["goals"], result["gentle_goals"]
        if (result["faults"] or any(type(x) is not int for x in (n, g, q))
                or not 0 < q <= g <= n or result.get("truncated", 0)):
            raise ValueError("Teacher evaluation needs valid, fault-free episodes and gentle goals")
        if self.adaptive:
            from .distill_select import _level
            _level(matches[0], toys, report["num_envs"])
        if toys in self.references and self.references[toys] == (n, g, q):
            return
        if toys < self.toys or (toys == self.toys and (self.episodes or self.streak)):
            raise ValueError("Cannot change thresholds for an earlier or active course window")
        self.references[toys] = (n, g, q)

    def thresholds(self):
        if self.adaptive:
            nominal, floors = gate_band(self.toys)
            if self.toys not in self.references:
                return nominal
            n, g, q = self.references[self.toys]
            return tuple(max(lo, min(hi, .90 * count / n))
                         for hi, lo, count in zip(nominal, floors, (g, q)))
        if self.toys in self.references:
            n, g, q = self.references[self.toys]
            return min(GOAL_PERCENT / 100, g / n), min(GENTLE_PERCENT / 100, q / n)
        return GOAL_PERCENT / 100, GENTLE_PERCENT / 100

    def observe(self, scores):
        """Only student-controlled completions vote, across maps at this level."""
        self.episodes += scores["episodes"]
        self.goals += scores["goals"]
        self.gentle_goals += scores["gentle_goals"]
        self.faults += scores["faults"]
        if self.episodes < WINDOW:
            return "collect"
        goal, gentle = self.thresholds()
        passed = (not self.faults and self.goals / self.episodes >= goal
                  and self.gentle_goals / self.episodes >= gentle)
        self.episodes = self.goals = self.gentle_goals = self.faults = 0
        self.streak = self.streak + 1 if passed else 0
        if self.streak < STREAK:
            return "pass" if passed else "hold"
        self.streak = 0
        if self.level == len(self.levels) - 1:
            return "complete"
        self.level += 1
        return "promote"

    def teacher_floor(self, iteration, steps=32):
        if not self.promoted_at:
            return 0.
        age = iteration - self.promoted_at - 1
        return .25 * max(0., 1. - age * steps / (BOOST_ITERS * 32))

    def advance(self, scores, iteration, layout_iters):
        # Log the window that actually produced this decision, even if observe
        # clears it. The checkpoint always describes the next rollout.
        level = self.level
        goal_min, gentle_min = self.thresholds()
        n = self.episodes + scores["episodes"]
        goals = self.goals + scores["goals"]
        gentle = self.gentle_goals + scores["gentle_goals"]
        faults = self.faults + scores["faults"]
        decision = self.observe(scores)
        if decision == "promote":
            self.promoted_at = iteration
        self.layout_steps += 1
        if decision == "promote" or self.layout_steps >= layout_iters:
            self.layout += 1
            self.layout_steps = 0
        return dict(level=level, next_toys=self.toys, next_level=self.level, course_decision=decision,
                    course_goal_min=goal_min, course_gentle_min=gentle_min,
                    course_streak=self.streak, window_episodes=n, window_goal_rate=goals / n if n else None,
                    window_gentle_rate=gentle / n if n else None, window_faults=faults)
