"""Stratified 12-level dense toy obstacle course generator for LoNG-Toy-T1-v0."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

TOY_COUNTS: tuple[int, ...] = (4, 6, 8, 12, 16, 20, 24, 32, 48, 64, 80, 96)
TOY_SCENES: tuple[str, ...] = tuple(f"toy_l{i}_{n}" for i, n in enumerate(TOY_COUNTS))
MAX_TOY_BOXES: int = 96

TOY_BUDGET_S: dict[str, float] = {
    name: (22.0 if count <= 12 else 20.0 if count <= 32 else 18.0)
    for name, count in zip(TOY_SCENES, TOY_COUNTS)
}


@dataclass(frozen=True)
class ToyFieldSpec:
    zone_x_min: float = 0.45
    zone_x_max: float = 3.05
    zone_y_half: float = 0.55
    grid_nx: int = 16
    grid_ny: int = 8
    height_min: float = 0.025
    height_max: float = 0.067
    half_xy_min: float = 0.035
    half_xy_max: float = 0.095
    start_clear_radius: float = 0.55
    goal_x: float = 3.27
    arrival_x: float = 3.12
    fan_fov_deg: float = 112.0
    goal_clear_radius: float = 0.55
    lane_spacing: float = 16.0


def toy_layout(
    count: int,
    seed: int,
    spec: ToyFieldSpec = ToyFieldSpec(),
    max_boxes: int = MAX_TOY_BOXES,
) -> np.ndarray:
    if count < 0 or count > max_boxes:
        raise ValueError(f"count={count} must be in [0, {max_boxes}]")

    rng = np.random.default_rng(int(seed) & 0xFFFFFFFF)
    boxes = np.zeros((max_boxes, 5), dtype=np.float32)
    if count == 0:
        return boxes

    dx = (spec.zone_x_max - spec.zone_x_min) / spec.grid_nx
    dy = (2.0 * spec.zone_y_half) / spec.grid_ny

    candidates: list[tuple[int, int]] = []
    for ix in range(spec.grid_nx):
        cx0 = spec.zone_x_min + (ix + 0.5) * dx
        for iy in range(spec.grid_ny):
            cy0 = -spec.zone_y_half + (iy + 0.5) * dy
            if math.hypot(cx0, cy0) < spec.start_clear_radius:
                continue
            if math.hypot(cx0 - spec.goal_x, cy0) < spec.goal_clear_radius:
                continue
            candidates.append((ix, iy))

    order = rng.permutation(len(candidates))
    n_place = min(count, len(candidates))

    for k in range(n_place):
        ix, iy = candidates[int(order[k])]
        cell_x0 = spec.zone_x_min + ix * dx
        cell_y0 = -spec.zone_y_half + iy * dy

        hx = float(rng.uniform(spec.half_xy_min, min(spec.half_xy_max, 0.45 * dx)))
        hy = float(rng.uniform(spec.half_xy_min, min(spec.half_xy_max, 0.45 * dy)))
        top = float(rng.uniform(spec.height_min, spec.height_max))

        jitter_x = max(0.0, 0.5 * dx - hx)
        jitter_y = max(0.0, 0.5 * dy - hy)
        cx = cell_x0 + 0.5 * dx + float(rng.uniform(-jitter_x, jitter_x))
        cy = cell_y0 + 0.5 * dy + float(rng.uniform(-jitter_y, jitter_y))

        boxes[k] = (cx, cy, hx, hy, top)

    return boxes


def toy_courses(
    scene: str,
    seed: int,
    spec: ToyFieldSpec = ToyFieldSpec(),
    max_boxes: int = MAX_TOY_BOXES,
) -> tuple[np.ndarray, np.ndarray, int]:
    if scene == "curriculum":
        counts: Sequence[int] = TOY_COUNTS
    elif scene in TOY_SCENES:
        idx = TOY_SCENES.index(scene)
        counts = (TOY_COUNTS[idx],)
    else:
        raise ValueError(f"Unknown toy scene '{scene}'. Expected 'curriculum' or one of {TOY_SCENES}")

    num_lanes = len(counts)
    offsets = np.arange(num_lanes, dtype=np.float32) * spec.lane_spacing
    offsets -= 0.5 * (num_lanes - 1) * spec.lane_spacing

    boxes = np.zeros((num_lanes, max_boxes, 5), dtype=np.float32)
    for j, cnt in enumerate(counts):
        boxes[j] = toy_layout(cnt, seed=seed + j * 1009, spec=spec, max_boxes=max_boxes)
    return offsets, boxes, num_lanes


def sample_fan_goal_np(
    num_envs: int,
    rng: np.random.Generator,
    spec: ToyFieldSpec = ToyFieldSpec(),
) -> np.ndarray:
    half_rad = math.radians(0.5 * spec.fan_fov_deg)
    angles = rng.uniform(-half_rad, half_rad, size=(num_envs,))
    goal_x = np.full((num_envs,), spec.goal_x, dtype=np.float32)
    raw_y = spec.goal_x * np.tan(angles)
    max_y = max(0.25, spec.zone_y_half - 0.15)
    goal_y = np.clip(raw_y, -max_y, max_y).astype(np.float32)
    goal_yaw = np.arctan2(goal_y, goal_x).astype(np.float32)
    return np.stack([goal_x, goal_y, goal_yaw], axis=-1)
