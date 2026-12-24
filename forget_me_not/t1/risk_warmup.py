"""V8 pre-update forecast checks. Never adjust the gate inside a PPO rollout."""
from dataclasses import asdict, dataclass, field, fields
import math


# These are experimental feedback thresholds, independent of course promotion.
# A level can last only two 2048-segment windows. Use shorter windows so that
# a clean pair can finish even when the level changes in the middle of a rollout.
SETTINGS = dict(warmup=500, ramp=1000, window=1024, consecutive=2,
                arrival=.90, success=.35, gait=.84, fall=.02,
                min_positive=64, collision_skill=.35, contact200_skill=.30,
                first200_skill=.10, contact200_recall=.50, margin_recall=.65)
CHANNELS = ("collision", "contact200", "first200")
COUNTS = ("segments", "arrivals", "successes", "falls", "rollout_samples",
          "margin_tp", "margin_positives", "contact200_tp")
TOTALS = (*COUNTS, "gait_sum", *(k+s for k in CHANNELS for s in ("_candidates", "_positives", "_sse")))


def current_cohort(batch, current):
    """During a curriculum transition, score only lanes already on the new field.

    Reuse recorded pre-update predictions, with no additional actor calls.
    A lane that resets into this level mid-rollout joins on the next rollout.
    """
    import torch
    from . import first_hit, risk_metrics
    from .packed import _frame_schedule

    ids = torch.as_tensor(current.nonzero()[0], device=batch["fresh"].device)
    keys = ("fresh", "done", "segment_done", "arrived", "success", "fall", "gait_match",
            "first_bin", "first_valid", "first_target", "first_frames", "contact_valid",
            "contact_target", "contact_frames", "risk_frames")
    rows = {k: batch[k].index_select(1, ids) for k in keys}
    schedule = _frame_schedule(rows, len(rows["first_frames"]), cuts=[])
    idx = schedule.frame_t, schedule.rows
    clearance = batch["clearance"][schedule.frame_t, ids[:, None]]
    stats = risk_metrics.diagnostics(rows["risk_frames"].transpose(0, 1), schedule.valid, clearance)
    stats.update(first_hit.diagnostics(rows, schedule))
    stats.update(risk_metrics.contact_diagnostics(rows["contact_frames"].transpose(0, 1),
                 schedule.valid & rows["contact_valid"][idx], rows["contact_target"][idx]))
    stats.update(segments=rows["segment_done"].sum(), arrivals=rows["arrived"].sum(),
                 successes=rows["success"].sum(), falls=rows["fall"].sum(),
                 gait_match=rows["gait_match"].float().mean())
    cohort = dict(zip(stats, torch.stack([v.float() for v in stats.values()]).cpu().tolist()))
    cohort["rollout_samples"] = rows["fresh"].numel()
    return cohort


def _skill(total, key):
    n = total[key+"_candidates"]
    hits = total[key+"_positives"]
    return 1. - total[key+"_sse"] / (hits * (1.-hits/n)) if 0 < hits < n else 0.


def _check(total):
    p = SETTINGS
    for k in CHANNELS:
        hits = total[k+"_positives"]
        if min(hits, total[k+"_candidates"]-hits) < p["min_positive"]:
            return 2
    if total["margin_positives"] < p["min_positive"]:
        return 2
    n = total["segments"]
    if (total["arrivals"] < n*p["arrival"] or total["successes"] < n*p["success"]
            or total["falls"] > n*p["fall"]
            or total["gait_sum"] < total["rollout_samples"]*p["gait"]):
        return 3
    if (any(_skill(total, key) < p[key+"_skill"] for key in CHANNELS)
            or total["margin_tp"] < p["margin_recall"]*total["margin_positives"]
            or total["contact200_tp"] < p["contact200_recall"]*total["contact200_positives"]):
        return 4
    return 0


@dataclass
class RiskGate:
    level: int = -1
    windows: int = 0
    streak: int = 0
    steps: int = 0
    block: int = 1
    last_ready: bool = False
    total: dict = field(default_factory=lambda: dict.fromkeys(TOTALS, 0.))

    @property
    def alpha(self):
        return self.steps / SETTINGS["ramp"]

    def snapshot(self):
        return asdict(self)

    @classmethod
    def restore(cls, ckpt):
        try:
            run = ckpt["training"]
            state = ckpt["risk_gate"]
            if set(state) != {f.name for f in fields(cls)}:
                raise ValueError
            gate = cls(**state)
            gate.total = gate.total.copy()
            if (run.get("first_risk_version") == 1 and run.get("risk_warmup") is True
                    and run["risk_schedule"] == SETTINGS and type(run["risk_alpha"]) in (float, int)
                    and run["risk_alpha"] == gate.alpha
                    and type(gate.last_ready) is bool and gate.level >= -1
                    and all(type(i) is int for i in (gate.level, gate.streak, gate.windows, gate.steps, gate.block))
                    and 0 <= gate.streak <= gate.windows and gate.block in range(7)
                    and 0 <= gate.steps <= SETTINGS["ramp"] and set(gate.total) == set(TOTALS)
                    and (gate.block != 0 or gate.streak >= SETTINGS["consecutive"])
                    and all(type(v) in (int, float) and math.isfinite(v) and v >= 0 for v in gate.total.values())
                    and gate.total["segments"] < SETTINGS["window"]):
                return gate
        except (KeyError, TypeError, ValueError, AttributeError):
            pass
        raise ValueError("Missing or incompatible V8 risk gate checkpoint")

    def _reset(self, block):
        self.streak = 0
        self.block = block
        self.total = dict.fromkeys(TOTALS, 0.)

    def update(self, iteration, before, row):
        # Use only prospective (pre-PPO) predictions. Pool by sample count,
        # not by averaging per-iteration percentages across small cohorts.
        used = self.alpha
        level = int(row["level"])
        if self.level != level or before != level:
            self.level = level
            self._reset(2)
        if iteration <= SETTINGS["warmup"]:
            self._reset(1)
        elif before != level or level < 1:
            self._reset(2)
        elif (row["numeric_reset"] or not row["ppo_steps"] or row["wheel_sweep_invalid"]
              or any(row[k+"_invalid"] for k in CHANNELS)):
            self._reset(5)
        else:
            if self.block == 1:
                self.block = 2
            t = self.total
            for k in COUNTS:
                t[k] += row[k]
            t["gait_sum"] += row["gait_match"] * row["rollout_samples"]
            for k in CHANNELS:
                n = row[k+"_candidates"]
                t[k+"_candidates"] += n
                t[k+"_positives"] += row[k+"_positives"]
                t[k+"_sse"] += n * row[k+"_brier"]
            if t["segments"] >= SETTINGS["window"]:
                result = _check(t)
                self.windows += 1
                self.last_ready = result == 0
                self.streak = self.streak + 1 if self.last_ready else 0
                self.block = result or (0 if self.streak >= SETTINGS["consecutive"] else 6)
                self.total = dict.fromkeys(TOTALS, 0.)
            # Keep a learned input on level changes. Freeze its weight until
            # a new pair of same-level windows qualifies. Never toggle it off.
            if self.block == 0:
                self.steps = min(self.steps+1, SETTINGS["ramp"])
        return dict(risk_alpha=used, risk_alpha_next=self.alpha,
                    risk_gate_windows=self.windows, risk_gate_streak=self.streak,
                    risk_gate_ready=int(self.last_ready), risk_gate_level=level,
                    risk_gate_progress=self.total["segments"]/SETTINGS["window"],
                    risk_gate_block=self.block)
