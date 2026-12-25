"""Unified evaluation protocol shared by FMN-V7-RiskField and LoNG-RiskField branches.

Guarantees identical seeds, 12-level toy counts, 20 ms debounced collision tracking,
light-touch/zero-collision thresholds, risk-field calibration (Brier, ECE, distance bands),
and 0/2/5 cm odometry-drift hazard recall across both branches.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any

import numpy as np

UNIFIED_TOY_COUNTS: tuple[int, ...] = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96)
UNIFIED_EVAL_SEEDS: tuple[int, ...] = (780001, 780002, 780003)
UNIFIED_DRIFT_LEVELS_M: tuple[float, ...] = (0.0, 0.02, 0.05)


@dataclass(frozen=True)
class UnifiedEvalConfig:
    toy_counts: tuple[int, ...] = UNIFIED_TOY_COUNTS
    eval_seeds: tuple[int, ...] = UNIFIED_EVAL_SEEDS
    arrival_x_m: float = 3.12
    goal_x_m: float = 3.27
    collision_force_threshold_n: float = 0.5
    collision_debounce_s: float = 0.020
    light_touch_max_events: int = 2
    light_touch_max_peak_n: float = 60.0
    drift_levels_m: tuple[float, ...] = UNIFIED_DRIFT_LEVELS_M
    ece_bins: int = 10


@dataclass
class BranchEvalSummary:
    branch_name: str
    toy_count: int
    episodes: int
    arrival_rate: float
    light_touch_rate: float
    zero_collision_rate: float
    mean_collision_events: float
    p95_collision_events: float
    mean_peak_force_n: float
    p95_peak_force_n: float
    brier_score: float
    ece: float
    band_pred_mean: dict[str, float] = field(default_factory=dict)
    front_foot_recall_by_drift_cm: dict[str, float] = field(default_factory=dict)
    rear_wheel_recall_by_drift_cm: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_brier_and_ece(
    pred_prob: np.ndarray,
    target_prob: np.ndarray,
    mask: np.ndarray | None = None,
    n_bins: int = 10,
) -> tuple[float, float]:
    """Compute Brier score and Expected Calibration Error on masked cells."""
    p = np.asarray(pred_prob, dtype=np.float64).ravel()
    y = np.asarray(target_prob, dtype=np.float64).ravel()
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        p, y = p[m], y[m]
    if p.size == 0:
        return 0.0, 0.0

    brier = float(np.mean((p - y) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (p >= lo) & (p <= hi if i == n_bins - 1 else p < hi)
        if np.any(in_bin):
            ece += (np.sum(in_bin) / p.size) * abs(float(np.mean(p[in_bin])) - float(np.mean(y[in_bin])))
    return brier, float(ece)


def compute_distance_band_means(
    pred_prob: np.ndarray,
    margin_m: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Mean predicted risk probability across 4 distance bands from toy edges."""
    p = np.asarray(pred_prob, dtype=np.float64).ravel()
    d = np.asarray(margin_m, dtype=np.float64).ravel()
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        p, d = p[m], d[m]
    bands = {
        "0_3cm": (d >= 0.0) & (d < 0.03),
        "3_6cm": (d >= 0.03) & (d < 0.06),
        "6_10cm": (d >= 0.06) & (d < 0.10),
        "gt_10cm": d >= 0.10,
    }
    return {k: (float(np.mean(p[sel])) if np.any(sel) else 0.0) for k, sel in bands.items()}


def compute_hazard_recall(
    pred_risk_at_leg: np.ndarray,
    gt_hazard_at_leg: np.ndarray,
    threshold: float = 0.5,
) -> float:
    """Recall of hazardous footholds (gt_hazard_at_leg >= threshold)."""
    p = np.asarray(pred_risk_at_leg, dtype=np.float64).ravel()
    g = np.asarray(gt_hazard_at_leg, dtype=np.float64).ravel()
    pos = g >= threshold
    if not np.any(pos):
        return 1.0
    return float(np.mean(p[pos] >= threshold))


def summarize_branch_eval(
    branch_name: str,
    toy_count: int,
    reached: np.ndarray,
    collision_events: np.ndarray,
    peak_forces_n: np.ndarray,
    pred_field: np.ndarray,
    gt_field: np.ndarray,
    margin_m: np.ndarray,
    observed_mask: np.ndarray | None = None,
    front_recall_by_drift: dict[str, float] | None = None,
    rear_recall_by_drift: dict[str, float] | None = None,
    cfg: UnifiedEvalConfig = UnifiedEvalConfig(),
) -> BranchEvalSummary:
    reached_b = np.asarray(reached, dtype=bool)
    events_i = np.asarray(collision_events, dtype=np.int32)
    peaks_f = np.asarray(peak_forces_n, dtype=np.float32)

    light_touch = (
        reached_b
        & (events_i <= cfg.light_touch_max_events)
        & (peaks_f <= cfg.light_touch_max_peak_n)
    )
    zero_col = reached_b & (events_i == 0)
    brier, ece = compute_brier_and_ece(pred_field, gt_field, observed_mask, n_bins=cfg.ece_bins)
    bands = compute_distance_band_means(pred_field, margin_m, observed_mask)

    return BranchEvalSummary(
        branch_name=branch_name,
        toy_count=int(toy_count),
        episodes=int(reached_b.size),
        arrival_rate=float(np.mean(reached_b)) if reached_b.size else 0.0,
        light_touch_rate=float(np.mean(light_touch)) if reached_b.size else 0.0,
        zero_collision_rate=float(np.mean(zero_col)) if reached_b.size else 0.0,
        mean_collision_events=float(np.mean(events_i)) if events_i.size else 0.0,
        p95_collision_events=float(np.percentile(events_i, 95)) if events_i.size else 0.0,
        mean_peak_force_n=float(np.mean(peaks_f)) if peaks_f.size else 0.0,
        p95_peak_force_n=float(np.percentile(peaks_f, 95)) if peaks_f.size else 0.0,
        brier_score=brier,
        ece=ece,
        band_pred_mean=bands,
        front_foot_recall_by_drift_cm=dict(front_recall_by_drift or {}),
        rear_wheel_recall_by_drift_cm=dict(rear_recall_by_drift or {}),
    )


def format_comparison_markdown(summaries: list[BranchEvalSummary]) -> str:
    """Render an apples-to-apples Markdown comparison table across branches."""
    lines = [
        "| Branch | Toys | Arrival | Light-Touch | Zero-Col | Events (mean/p95) | Peak N (mean/p95) | Brier | ECE | Rear Recall @5cm |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in summaries:
        r5 = s.rear_wheel_recall_by_drift_cm.get("5cm", float("nan"))
        r5_str = f"{r5 * 100:.1f}%" if np.isfinite(r5) else "N/A"
        lines.append(
            f"| {s.branch_name} | {s.toy_count} | {s.arrival_rate * 100:.1f}% | "
            f"{s.light_touch_rate * 100:.1f}% | {s.zero_collision_rate * 100:.1f}% | "
            f"{s.mean_collision_events:.2f}/{s.p95_collision_events:.1f} | "
            f"{s.mean_peak_force_n:.1f}/{s.p95_peak_force_n:.1f} | "
            f"{s.brier_score:.4f} | {s.ece:.4f} | {r5_str} |"
        )
    return "\n".join(lines)


def save_eval_json(summaries: list[BranchEvalSummary], path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump([s.to_dict() for s in summaries], f, indent=2, ensure_ascii=False)
