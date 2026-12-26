"""Simulation-only task scoring. No element of this module produces actor input."""
import mujoco as mj
import numpy as np

from .contract import DT

MOVES = ("forward", "lateral", "reverse", "turn", "diagonal")


def make_route(terrain, spec, stand):
    """Compile sparse navigation instructions before reset, independent of live state."""
    if stand or spec.mode == "velocity":
        return np.zeros((1, 2))
    if spec.classic:
        return terrain.goal[None, :].copy()
    if spec.mode == "start_stop":
        return np.stack([terrain.goal * .45, terrain.goal])
    route = np.asarray(terrain.waypoints, dtype=float).reshape(-1, 2)
    if spec.mode == "traverse":
        route = np.vstack((route, terrain.exit_goal))
    return route.copy()


def stable(data, feet):
    return bool(feet["double_support"] and data.xmat[1, 8] > .94
                and np.linalg.norm(data.qvel[:3]) < .12
                and np.linalg.norm(data.qvel[3:6]) < .45
                and feet["slip"].max() < .10 and feet["assist_force"] < 3.)


class TaskMonitor:
    """Track true passage, support and stop events separately from the onboard route."""

    def __init__(self, spec, route, model, start_z, stand):
        self.spec, self.route = spec, route
        self.stand = stand
        self.hold = self.mid_hold = self.top_hold = 0
        self.mid_stop = self.platform_reached = False
        self.collisions = self.assists = self.cooldown = self.pressure_ticks = 0
        self.assisted = False
        self.leg_cycles = np.zeros(2, int)
        self.single_support = np.zeros(2, int)
        self.slip_sum = 0.
        self.contact_ticks = 0
        self.moves = {k: [0., 0] for k in MOVES}
        self.tracking = self.progress = self.last_z_gain = 0.
        self.peak_height = 0.
        self.start_z = start_z
        self.next_gate = 0
        self.full_path = np.vstack((np.zeros(2), route))
        self.lengths = np.linalg.norm(np.diff(self.full_path, axis=0), axis=1)
        self.total = float(self.lengths.sum())
        self.platform_height = 0.
        self.used_surface = False
        self.gates = []
        self.last_xy = np.zeros(2)
        if not stand:
            # A broad corridor cross-section prevents walking around the outer
            # side of a wall or skirt of a ramp. These gates constrain the pelvis.
            for i in range(model.ngeom):
                g = model.geom(i)
                if spec.scene == "corridor" and g.name == "barrier_wall_left":
                    right = model.geom("barrier_wall_right")
                    self.gates.extend((g.pos[0]+dx*g.size[0], right.pos[1]+right.size[1], g.pos[1]-g.size[1])
                                      for dx in (-.85, 0., .85))
                if (g.name.startswith(("step_hurdle_", "step_threshold", "step_low_", "step_stairs_"))
                        or g.type[0] == mj.mjtGeom.mjGEOM_HFIELD):  # height fields checked by their projected extent below
                    if g.type[0] == mj.mjtGeom.mjGEOM_HFIELD:
                        half_length, half_width = model.hfield_size[g.dataid[0], :2]
                        xs = g.pos[0] + half_length * np.array([-.70, 0., .70])
                    else:
                        half_width = g.size[1]
                        xs = [g.pos[0]]
                    self.gates.extend((x, g.pos[1]-half_width+.08, g.pos[1]+half_width-.08)
                                      for x in xs)
            if spec.scene == "rubble":
                # Three broad pelvis crossings through the rubble strip. Gaps
                # between chunks remain legal. No need to step on a specific rock.
                self.gates.extend((x, -.53, .53) for x in (.82, 1.88, 2.97))
        self.gates = sorted(row for row in self.gates if .1 < row[0] < self.route[-1, 0]-.20)
        self.passed = 0
        if spec.climbing:
            platform = model.geom("platform")
            self.platform_height = float(platform.pos[2] + platform.size[2])
            self.center = platform.pos[:2].copy()
            self.half = platform.size[:2].copy()
            self.torso = [model.body(k).id for k in (
                "pelvis", "torso_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link")]

    def progress_along_route(self, xy):
        # Broad route gates are for base passage. They never specify a foot pose.
        if self.total < .01:
            return 0., 0.
        old = self.next_gate
        if old < len(self.route) - 1 and np.linalg.norm(xy - self.route[old]) < .34:
            self.next_gate += 1
        i = self.next_gate
        start, end = self.full_path[i:i+2]
        length = max(.001, self.lengths[i])
        unit = (end - start) / length
        along = np.clip((xy - start) @ unit, 0., length)
        error = np.linalg.norm(xy - (start + along * unit))
        return float((self.lengths[:i].sum() + along) / self.total), float(error)

    def cross_gate(self, xy):
        """Count a forward pelvis crossing at the physical section, never proximity."""
        old = self.last_xy
        self.last_xy = xy.copy()
        if self.passed == len(self.gates):
            return False
        x, low, high = self.gates[self.passed]
        dx = xy[0] - old[0]
        if not (0. < dx < .12 and old[0] < x <= xy[0]):
            return False
        y = old[1] + (xy[1] - old[1]) * (x - old[0]) / dx
        if low <= y <= high:
            self.passed += 1
            return True
        return False

    def top_support(self, data, info):
        if not self.spec.climbing:
            return False
        z = self.platform_height
        # Require sustained loading on the actual platform, both feet over the
        # deck, and the body mass and torso clear of its rim. No target point.
        if not (np.all(info["platform_load"] > 3.) and info["double_support"]
                and np.all(np.abs(info["foot_world"][:, 2] - z) < .045)):
            return False
        trunk = np.vstack((data.xpos[self.torso, :2], data.subtree_com[1, :2]))
        return bool(np.all(np.abs(trunk - self.center) < self.half - .055)
                    and info["heel"].all() and info["toe"].all()
                    and data.qpos[2] - z > .78 * self.start_z)

    def _tracking(self, previous, stage, info):
        """Score the action interval against the command issued at its start."""
        command = previous["command"].astype(float)
        actual = info["delta"].astype(float) / DT
        weights = np.array([1., 1., .30])
        error = np.linalg.norm((actual - command) * weights)
        demand = np.linalg.norm(command * weights)
        score = float(np.clip(1. - error / max(.12, demand), 0., 1.))
        if stage in self.moves:
            self.moves[stage][0] += score
            self.moves[stage][1] += 1
        total = sum(n for _, n in self.moves.values())
        self.tracking = sum(v for v, _ in self.moves.values()) / max(total, 1)
        return score

    def record_contacts(self, info):
        force = info["obstacle_force"]
        new_hit = force > 8. and self.cooldown == 0
        self.cooldown = 10 if force > 8. else max(0, self.cooldown - 1)
        self.collisions += int(new_hit)
        # A brief brush counts as one event. Leaning on a wall for the
        # entire passage must not benefit from the event debounce.
        self.pressure_ticks = self.pressure_ticks + 1 if force > 8. else 0
        braced = info["assist_force"] > 3.
        self.assists += int(braced and not self.assisted)
        self.assisted = braced
        # A simultaneous hop or a chattering sensor cannot count for both legs.
        self.leg_cycles += info["touchdown"] & (self.single_support >= 5)
        swinging = ~info["contact"] & info["contact"][::-1]
        self.single_support = np.where(swinging, self.single_support + 1, 0)
        self.slip_sum += float(info["slip"].sum())
        self.contact_ticks += int(info["contact"].sum())
        return new_hit

    def _climbing(self, env, info, on_top, steady, terms):
        h = self.platform_height
        feet = info["foot_world"]
        rising = np.clip((env.pose[2] - self.start_z) / h, 0., 1.)
        # Feet actually loaded on top earn more progress than merely jumping.
        top_feet = (info["platform_load"] > 3.).mean()
        height_gain = .45 * rising + .55 * top_feet
        self.peak_height = max(self.peak_height, float(env.pose[2] - self.start_z))
        if not self.platform_reached:
            terms["elevation"] = 1.6 * float(height_gain - self.last_z_gain)
            terms["brace"] = .12 * DT * float(self.assisted and rising > .05)
        self.last_z_gain = height_gain
        self.top_hold = self.top_hold + 1 if on_top and steady else 0
        if self.top_hold >= 50 and not self.platform_reached:
            self.platform_reached = True
            terms["summit"] = 1.25
        if self.spec.mode == "climb":
            return self.top_hold >= 50
        clear = (feet[:, 0] > self.center[0] + self.half[0]).all()
        ground = (np.abs(feet[:, 2]) < .045).all()
        down = (self.platform_reached and clear and ground and steady
                and info["goal_error_m"] <= .20)
        self.hold = self.hold + 1 if down else 0
        return self.hold >= 50

    def step(self, env, info, previous, stage):
        data, xy = env.data, env.pose[:2]
        mode = self.spec.mode
        steady = stable(data, info)
        collision = self.record_contacts(info)
        on_top = self.top_support(data, info)
        track = self._tracking(previous, stage, info)
        pit = bool(np.any(info["contact"] & (info["foot_world"][:, 2] < -.25)))
        # A high surface ahead of the pelvis is not necessarily supporting it.
        # Never subtract the deck height just because the pelvis crossed its edge.
        base_above_feet = data.qpos[2] - info["foot_world"][:, 2].min()
        failed_posture = (data.xmat[1, 8] < (.35 if self.spec.climbing else .62)
                          or base_above_feet < (.135 if self.spec.climbing else .235))
        fell = bool(info["body_hit"] or failed_posture or pit)
        terms = {"collision": -.30 * collision, "contact_pressure": -.25 * DT * (info["obstacle_force"] > 8.)}
        mean_slip = self.slip_sum / max(1, self.contact_ticks)
        walked = bool((self.leg_cycles > 0).all() and mean_slip < .22)
        settled = False
        qualified = True
        route_error = 0.
        if self.stand:
            self.hold = self.hold + 1 if steady and np.linalg.norm(xy) <= .10 else 0
            settled = self.hold >= 150
        elif mode == "velocity":
            self.progress = min(1., env.tick / sum(s[0] for s in env.nav.program))
            self.hold = self.hold + 1 if stage == "stop" and steady else 0
            settled = self.hold >= 50
            qualified = (walked and self.tracking >= .55
                         and all(n and v/n >= .30 for v, n in self.moves.values()))
            terms["tracking"] = 1.4 * DT * (track - .45)
        else:
            if self.cross_gate(xy):
                terms["crossing"] = .12
            self.used_surface |= info["slope_load"] > 5.
            progress, route_error = self.progress_along_route(xy)
            delta = (progress - self.progress) * self.total
            self.progress = progress
            terms["passage"] = 1.6 * float(np.clip(delta, -.05, .05))
            terms["deviation"] = -.65 * DT * max(0., route_error - .18)
            if self.spec.climbing:
                settled = self._climbing(env, info, on_top, steady, terms)
            else:
                if mode == "start_stop":
                    paused = stage == "pause" and steady and np.linalg.norm(xy - self.route[0]) < .20
                    self.mid_hold = self.mid_hold + 1 if paused else 0
                    if self.mid_hold >= 25 and not self.mid_stop:
                        terms["mid_stop"] = .7
                        self.mid_stop = True
                # On slopes and stairs verify both feet reached the final deck.
                end_z = 0. if self.spec.classic else env.terrain.end_z
                deck = np.all(np.abs(info["foot_world"][:, 2] - end_z) < .06)
                radius = .12 if self.spec.classic else .20
                at_goal = (info["goal_error_m"] <= radius and steady and deck
                           and self.next_gate == len(self.route)-1)
                self.hold = self.hold + 1 if at_goal else 0
                settled = self.hold >= 50
                qualified = (walked and self.passed == len(self.gates)
                             and (mode != "start_stop" or self.mid_stop))
                if self.spec.scene in ("ramp", "rough", "cross_slope", "mixed"):
                    qualified = qualified and self.used_surface
                terms["settle"] = .35 * DT * float(at_goal)
                if self.spec.scene in ("stairs_up", "stairs_down", "low_steps", "ramp", "cross_slope"):
                    h = float(env.terrain.height(*xy))
                    relative = env.pose[2] - h
                    terms["height_control"] = -.35 * DT * min(1., abs(relative-self.start_z)/.10)
                if self.spec.scene in ("threshold", "hurdles", "stones", "gaps", "rough", "rubble"):
                    terms["swing"] = .30 * DT * info["metrics"]["clearance"]
        out = (np.linalg.norm(xy) > 3. if mode == "velocity"
               else route_error > .85 or (self.stand and np.linalg.norm(xy) > .55))
        if self.spec.classic and abs(xy[1]) > .65:
            out = True
        disqualified = (self.collisions > 1 or self.pressure_ticks >= 10
                        or info["obstacle_force"] > 180.)
        success = bool(settled and qualified and not (fell or out or disqualified))
        if out or disqualified:
            terms["route_failure"] = -1.
        if settled and not qualified:
            terms["incomplete"] = -.5
        info.update(success=success, fell=fell, settled=bool(settled), collision=bool(collision),
                    on_platform=on_top, task_reward=float(sum(terms.values())),
                    task_metrics={k: float(v) for k, v in terms.items()},
                    termination=("fall" if fell else "collision" if disqualified else "off_route" if out
                                 else "success" if success else "incomplete" if settled else "running"))
        return bool(fell or out or disqualified or settled)

    def fields(self):
        return dict(gates_passed=self.passed, gates_total=len(self.gates),
                    platform_height=self.platform_height, platform_reached=self.platform_reached,
                    collisions=self.collisions, support_assists=self.assists,
                    route_progress=self.progress, tracking_score=self.tracking,
                    mid_stop=self.mid_stop, top_hold=self.top_hold, peak_height_m=self.peak_height,
                    gait_cycles=self.leg_cycles.copy(), moves={k: v/max(1,n) for k,(v,n) in self.moves.items()})
