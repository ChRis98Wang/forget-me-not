"""CPU MuJoCo geometry check for V7 on flat ground with zero gait residuals.

At each 10 Hz delivery time, query the grid with the current noisy proprioception
and blended gait command. Use the simulator pose only to score future support
locations in that query frame. No depth rendering or trained weights are needed.
"""
import argparse
from collections import Counter, deque
import json
import math

import numpy as np
import torch

from . import domain, gait, uwb, waypoint
from .dynamic_footholds import query_geometry
from .env import T1Env, _CAMERA_STEPS
from .foothold_memory import ANCHORS
from .precision_terrain import V3_LEVELS
from .precision_walk import RADIUS


def _query(env, yaw, sensor, twist, frequency, duty):
    centres, path = query_geometry(torch.from_numpy(sensor).float(),
                                   torch.tensor([twist], dtype=torch.float32),
                                   frequency, duty)
    c, s = math.cos(yaw), math.sin(yaw)
    rotation = np.array([[c, -s], [s, c]])
    return env.steps, env.data.qpos[:2].copy(), rotation, centres[0].numpy(), path[0].numpy()


def _score(counts, query, tick, soles, landed, supported):
    stamp, origin, rotation, centres, path = query
    local = (soles - origin) @ rotation

    def covered(points, grid):
        # Outer centres of the 7 x 7 lattice at 2 cm spacing, inclusive.
        return (np.abs(points - grid) <= .06).all(axis=-1)

    active = np.concatenate((landed, supported))
    fixed = covered(local, ANCHORS) & active
    dynamic = covered(local, centres) & active
    counts["front"] += int(landed.sum())
    counts["front_fixed"] += int(fixed[:2].sum())
    counts["front_dynamic"] += int(dynamic[:2].sum())
    counts["rear"] += int(supported.sum())
    counts["rear_fixed"] += int(fixed[2:].sum())
    counts["rear_dynamic"] += int(dynamic[2:].sum())
    # Same time-aligned linear interpolation as risk_metrics.dynamic_diagnostics.
    frame = (tick - stamp) * gait.DT / .05
    left = int(frame)
    predicted = path[:, left] + (frame-left)*(path[:, left+1]-path[:, left])
    counts["rear_path"] += int((covered(local[2:], predicted) & supported).sum())


@torch.inference_mode()
def trial(seed, direction, distance):
    """Follow an outbound waypoint and reverse to the first UWB fix, holding yaw."""
    env = T1Env(terrain="flat", seed=seed, dr_preset="deploy")
    env.reset()
    data = env.data
    start = data.qpos[:2].copy()
    locator = uwb.SimUWB(1, "cpu", seed)
    home = locator.reset(torch.tensor([0]), torch.tensor(start[None], dtype=torch.float32))[0].numpy()
    heading = math.atan2(data.xmat[env._base, 3], data.xmat[env._base, 0])
    bearing = heading + math.radians(direction)
    outbound = start + distance * np.array([math.cos(bearing), math.sin(bearing)])
    deadline = 2. + distance / env.speed
    state = gait.GaitState()
    previous = None
    air = np.zeros(2, dtype=int)
    results = {}
    for leg, goal, endpoint in (("outbound", outbound, outbound), ("return", home, start)):
        counts = results[leg] = Counter(trials=1)
        # Keep the gait, sensors and 10 Hz clock continuous through the turn.
        # Exclude forecasts issued for the other leg from this leg's score.
        queries = deque()
        for step in range(math.ceil(deadline / gait.DT)):
            rotation = data.xmat[env._base].reshape(3, 3)
            yaw = math.atan2(rotation[1, 0], rotation[0, 0])
            xy = torch.tensor(data.qpos[None, :2], dtype=torch.float32)
            fix, head = locator.observe(xy, torch.tensor([yaw]), reset=env.steps == 0)
            cmd = waypoint.encode(np, fix[0].numpy(), head.item(), goal, heading, deadline-step*gait.DT)
            proprio = gait.proprio(data.qvel[3:6], -rotation[2], data.qpos[env._q],
                                   data.qvel[env._qd], env.prev, state)
            sensor, previous = domain.feedback(np, env.dr_state, np.array([env.steps]),
                                               proprio[None], previous)
            request = waypoint.walk_velocity(np, cmd, env.speed, -sensor[0, 5],
                                             forward_cap=V3_LEVELS[2][1], previous=state.speed)
            state = gait.walk_advance(state, request, env.frequency)
            if env.steps % _CAMERA_STEPS == 0:
                queries.append(_query(env, yaw, sensor, state.twist, env.frequency, env.duty))
            ref = gait.walk_reference(state, request, env.frequency, env.duty)
            contact, _ = env._physics(np.clip(ref, gait.LIMITS[:, 0], gait.LIMITS[:, 1]))
            env.steps += 1
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise FloatingPointError(f"Invalid state at seed {seed}, direction {direction}, {leg}")

            # Each measured contact belongs to at most one [100, 200) ms window.
            if queries and env.steps - queries[0][0] >= 2 * _CAMERA_STEPS:
                queries.popleft()
            if queries and env.steps - queries[0][0] >= _CAMERA_STEPS:
                landed = contact[:2] & (air >= 2)
                _score(counts, queries[0], env.steps, data.site_xpos[env._sites, :2], landed, contact[2:])
            air = np.where(contact[:2], 0, air + 1)

            error = np.linalg.norm(data.qpos[:2] - endpoint)
            if data.qpos[2] < .205 or data.xmat[env._base, 8] < .62:
                counts["falls"] += 1
                return results
            if error > distance + 1.25:
                counts["outside"] += 1
                return results
            if error <= RADIUS:
                counts["arrivals"] += 1
                break
        else:
            counts["timeouts"] += 1
            return results
    return results


def coverage(counts):
    row = {}
    for limb, modes in (("front", ("fixed", "dynamic")), ("rear", ("fixed", "dynamic", "path"))):
        total = counts[limb]
        row[limb + "_samples"] = total
        for mode in modes:
            key = limb + "_" + mode
            row[key + "_hits"] = counts[key]
            row[key + "_coverage"] = counts[key] / total if total else None
    return row


def report(direction, leg, counts):
    row = dict(direction_deg=direction, leg=leg, **coverage(counts))
    for name in ("trials", "arrivals", "falls", "outside", "timeouts"):
        row[name] = counts[name]
    print(json.dumps(row, allow_nan=False), flush=True)


class PolicyAudit:
    """Read-only paired queries on one policy's actual trajectory, including V5/V6."""

    def __init__(self, env, risk):
        self.sites = [env.model.site("sole_" + leg).id for leg in gait.LEGS]
        self.air = np.zeros(2, dtype=int)
        self.counts = [Counter(first_warning_events=0, first_warning_hits=0) if risk else Counter()
                       for _ in range(2)]
        self.queries = deque()
        self.last_stamp = None
        self.returning = self.dirty = False

    def issue(self, env, controller, yaw, sensor, returning):
        if returning != self.returning:
            self.returning, self.dirty = returning, False
            self.queries.clear()
        if controller.depth_time_s == self.last_stamp:
            return
        self.last_stamp = controller.depth_time_s
        policy = controller.policy
        if policy.dynamic_footholds:
            centres, path, *_ = policy.held_tracks(controller.memory)
            c, s = math.cos(yaw), math.sin(yaw)
            query = (env.steps, env.data.qpos[:2].copy(), np.array([[c, -s], [s, c]]),
                     centres[0].cpu().numpy().copy(), path[0].cpu().numpy().copy())
        else:
            # The baseline acts on its fixed grid. Compute the alternative
            # afterwards, using the pre-action sensors and the issued twist.
            query = _query(env, yaw, sensor[None], controller.state.twist,
                           controller.frequency, controller.duty)
        prob = (policy.held_contact_risk(controller.memory)[0].cpu().numpy().copy()
                if policy.collision_probability else None)
        self.queries.append((query, prob))

    def observe(self, env, contact):
        from .challenges import TOY_THRESHOLD
        tick = env.steps  # already incremented
        counts = self.counts[int(self.returning)]
        collision = env.tick_events > 0 or env.tick_peak > TOY_THRESHOLD
        while self.queries and tick - self.queries[0][0][0] > 10:
            self.queries.popleft()
        for query, prob in self.queries:
            lag = tick - query[0]
            if 5 <= lag < 10:
                _score(counts, query, tick, env.data.site_xpos[self.sites, :2],
                       contact[:2] & (self.air >= 2), contact[2:])
            # Onset during applied action t+5..t+9, matching training.
            if prob is not None and collision and not self.dirty and 6 <= lag <= 10:
                counts["first_warning_events"] += int(env.limb_toy_touch.sum())
                counts["first_warning_hits"] += int(((prob >= .5) & env.limb_toy_touch).sum())
        self.dirty |= collision
        self.air = np.where(contact[:2], 0, self.air+1)

    def result(self):
        return {leg: dict(c) for leg, c in zip(("outbound", "return"), self.counts)}


def pool_audits(rows):
    result = {}
    for leg in ("outbound", "return"):
        counts = Counter()
        for row in rows:
            counts.update(row["foothold_audit"][leg])
        result[leg] = coverage(counts)
        if "first_warning_events" in counts:
            n, hits = counts["first_warning_events"], counts["first_warning_hits"]
            result[leg].update(first_warning_events=n, first_warning_hits=hits,
                               first_warning_recall=hits/n if n else None)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, default=8, help="Paired seeds per direction")
    parser.add_argument("--directions", nargs="+", type=float, default=[0, 30, -30, 50, -50])
    parser.add_argument("--distance", type=float, default=1.5)
    args = parser.parse_args(argv)
    if args.seed < 0 or args.seeds < 1 or not .5 <= args.distance <= 2.6:
        parser.error("Use a nonnegative seed, positive seed count and distance in [0.5, 2.6] m")
    if not all(math.isfinite(direction) for direction in args.directions):
        parser.error("Expected finite directions in degrees")
    torch.set_num_threads(1)
    print(json.dumps(dict(kind="flat_ik_coverage", physics="native_mujoco_cpu", dr_preset="deploy",
                          localization="uwb", cap_mps=V3_LEVELS[2][1], query_hz=10,
                          lead_ms="[100,200)", front="touchdowns", rear="supported wheel ticks",
                          **vars(args)), allow_nan=False), flush=True)
    totals = {"outbound": Counter(), "return": Counter()}
    for direction in args.directions:
        sector = {leg: Counter() for leg in totals}
        for seed in range(args.seed, args.seed + args.seeds):
            for leg, counts in trial(seed, direction, args.distance).items():
                sector[leg].update(counts)
        for leg, counts in sector.items():
            totals[leg].update(counts)
            report(direction, leg, counts)
    for leg, counts in totals.items():
        report(None, leg, counts)


if __name__ == "__main__":
    main()
