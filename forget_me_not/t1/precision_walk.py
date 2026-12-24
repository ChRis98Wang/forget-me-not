"""Omnidirectional toy task for the Isaac Lab T1 stream.

Only the five local waypoint components cross the command interface. Geometry,
true motion, clearance and contacts are for simulation targets and scoring.
"""
import math
import torch

from . import challenges, gait, waypoint
from .precision_terrain import PREPARATION, V3_LEVELS

RADIUS = .16
NEAR_RANGE = .022
NEAR_WIDTH = .040
SWING_MARGIN = .012


def init(task, device, seed):
    task.goal_rng = torch.Generator(device=device).manual_seed(seed + 0x5701)
    task.anchors = torch.tensor([[.18, .16615], [.18, -.16615], [-.18, .134065], [-.18, -.134365]],
                                device=device)
    offsets = torch.arange(-3, 4, device=device)*.02
    task.query_offsets = torch.cartesian_prod(offsets, offsets)
    task.candidates = (task.anchors[:, None] + task.query_offsets).reshape(-1, 2)
    task.half_x = torch.tensor([.022, .022, .070, .070], device=device)
    task.half_y = torch.tensor([.022, .022, .015, .015], device=device)


def goals(task, xy, yaw, cap, level=4):
    """Start with short, forward goals. L4+ samples the original full plane."""
    r = torch.rand((6, len(xy)), device=xy.device, generator=task.goal_rng)
    # Include long straight legs alongside arbitrary azimuth changes. Heading can
    # stay fixed, converge to travel direction or be independent of travel.
    if level in PREPARATION:
        lo, hi, degrees = PREPARATION[level]
        az = yaw + math.radians(degrees)*(2*r[1]-1.)
        angle = yaw if level < 2 else torch.where(r[2] < .5, yaw, az)
        distance = lo + (hi-lo)*r[4]
    else:
        az = yaw + torch.where(r[0] < .25, .45, math.pi)*(2*r[1]-1.)
        angle = torch.where(r[2] < .40, yaw, torch.where(r[2] < .65, az, yaw + (2*r[3]-1.)*math.pi))
        distance = 1. + 3.6*r[4]
    target = xy + distance[:, None]*torch.stack((az.cos(), az.sin()), -1)
    pace = task.speed + (cap-task.speed)*r[5]
    blind = (az-yaw).cos() < math.cos(math.radians(56.))
    return target, angle, distance, 2. + distance/pace, blind


def reset(task, s, ids, starts, level, randomized):
    n = len(ids)
    device = ids.device
    cap = min(V3_LEVELS[level][1], task.waypoint_forward_cap)
    s["cap"][ids] = cap
    s["walk_level"][ids] = level
    xy = starts[:, :2]
    yaw = 2.*torch.atan2(starts[:, 6], starts[:, 3])
    goal, angle, distance, seconds, blind = goals(task, xy, yaw, cap, level)
    s["initial_blind"][ids] = blind
    for key, value in (("goal", goal), ("goal_yaw", angle), ("best", distance),
                       ("length", distance), ("remaining", seconds)):
        s[key][ids] = value
    if task.walk_reward_v3:
        fix = task.uwb.reset(ids, xy)
        if getattr(task, "walk_reward_v4", False):
            # The route can refer back to a recorded UWB fix or mission
            # waypoint, never a saved ground-truth pose at the switch.
            s["leg_origin"][ids] = fix
            if getattr(task, "walk_reward_v7", False):
                from . import precision_reward_v7
                if "trail_tip" not in s:
                    s["trail_tip"] = torch.empty_like(s["leg_origin"])
                s["trail_tip"][ids] = fix
                precision_reward_v7.reset(s, ids)
        s["prev_soles"][ids] = 0
        s["adjust_ticks"][ids] = 0
    else:
        noise = torch.rand((n, 4), device=device, generator=task.goal_rng) if randomized else torch.full(
            (n, 4), .5, device=device)
        s["cmd_bias"][ids] = (2*noise[:, :3]-1)*.015
        s["cmd_delay"][ids] = (noise[:, 3]*3.).long() if randomized else 0
        s["cmd_hist"][ids] = torch.cat((xy, yaw[:, None]), -1)[:, None]
    for key in ("twist", "air", "touched", "rear_active", "clean_distance", "since_landing",
                "dirty", "total", "worst"):
        s[key][ids] = 0


def command(task, s, xyz, yaw, reset=False):
    if task.walk_reward_v3:
        xy, heading = task.uwb.observe(xyz[:, :2], yaw, reset=reset)
        if getattr(task, "walk_reward_v7", False):
            # Preserve the delivered fix even if the simulator reuses qpos.
            s["uwb_xy"], s["uwb_heading"] = xy.clone(), heading
        # Debug outputs are attached to the metrics, never the observation.
        s["uwb_age_ms"] = task.uwb.age_s * 1000.
        s["uwb_error_mm"] = (xy - xyz[:, :2]).norm(dim=-1) * 1000.
        # Match T1Controller's handling of a target that has drifted past 5 m.
        remaining = s["remaining"]
        distance = (s["goal"]-xy).norm(dim=-1).clamp_min(waypoint.MAX_DISTANCE)
        remaining = torch.where(remaining > 2., 2. + (remaining-2.)*(waypoint.MAX_DISTANCE/distance),
                                remaining)
        return waypoint.encode(task.xp, xy, heading, s["goal"], s["goal_yaw"], remaining)
    current = torch.cat((xyz[:, :2], yaw[:, None]), -1)
    if not reset:
        s["cmd_hist"] = torch.cat((current[:, None], s["cmd_hist"][:, :2]), 1)
    pose = s["cmd_hist"].gather(1, s["cmd_delay"][:, None, None].expand(-1, 1, 3))[:, 0]
    pose = pose + s["cmd_bias"]
    return waypoint.encode(task.xp, pose[:, :2], pose[:, 2], s["goal"], s["goal_yaw"], s["remaining"])


def clearance(points, boxes, rx, ry, *, swing_z=None):
    """Planar separation, with optional height relief on current swing feet only."""
    dx = (points[..., 0, None] - boxes[:, None, :, 0]).abs() - boxes[:, None, :, 2] - rx[..., None]
    dy = (points[..., 1, None] - boxes[:, None, :, 1]).abs() - boxes[:, None, :, 3] - ry[..., None]
    gap = torch.maximum(dx, dy).masked_fill_(boxes[:, None, :, 4] <= 0, .06)
    if swing_z is not None:
        # Convert z clearance to the same linear risk scale as near. Take
        # the max *per part* before reducing: clearing a low piece does not
        # clear a taller neighbour. Leave the 120 ms preview purely planar.
        z_gap = (swing_z[..., None] - boxes[:, None, :, 4]) * (NEAR_WIDTH / SWING_MARGIN)
        current = gap[:, :swing_z.shape[1]]
        current.copy_(torch.maximum(current, z_gap + (NEAR_RANGE - NEAR_WIDTH)))
    return gap.amin(-1).clamp(-.06, .06)


def extents(task, yaw):
    c, s = yaw.cos().abs()[:, None], yaw.sin().abs()[:, None]
    # The forefeet are round. Rear wheels need a yaw-dependent envelope.
    hx, hy = task.half_x, task.half_y
    return (torch.cat((hx[:2].expand(len(c), -1), c*hx[2:]+s*hy[2:]), -1),
            torch.cat((hy[:2].expand(len(c), -1), s*hx[2:]+c*hy[2:]), -1))


def labels(task, xyz, yaw, layout, ids):
    """4 × 7 × 7 targets, only on the rows actually used by the auxiliary loss."""
    out = xyz.new_zeros((len(xyz), 196))
    if not len(ids):
        return out
    for ix in ids.split(128):
        angle = yaw[ix]
        c, s = angle.cos(), angle.sin()
        basis = torch.stack((c, s, -s, c), -1).view(-1, 2, 2)
        xy = task.candidates @ basis + xyz[ix, None, :2]
        rx, ry = extents(task, angle)
        out[ix] = clearance(xy, layout[ix], rx.repeat_interleave(49, 1), ry.repeat_interleave(49, 1))
    return out


def finish(task, data, state, action, phase, speed, stance, lift, contacts, before, level):
    s = dict(state)
    xyz, v = data.qpos[:, :3], data.qvel
    pos = xyz[:, :2]
    r = data.xmat[:, task.base].reshape(-1, 3, 3)
    yaw = torch.atan2(r[:, 1, 0], r[:, 0, 0])
    c, sn = yaw.cos(), yaw.sin()
    goal, cmd = s["goal"], s["walk_cmd"]
    dist = (goal-pos).norm(dim=-1)
    old = (goal-before).norm(dim=-1)
    progress = (s["best"]-dist).clamp_min(0.)
    best = torch.minimum(s["best"], dist)
    # No global y or heading boundary. A failure means a fall, a real deadline
    # miss, or moving much farther away than at the start of the active leg.
    fall = (xyz[:, 2] < .205) | (r[:, 2, 2] < .62)
    outside = (dist > s["length"] + 1.25) & ~fall
    hit = (dist <= RADIUS) & ~(fall | outside)
    remaining = s["remaining"]-gait.DT
    timeout = (remaining <= 0) & ~(hit | fall | outside)
    failed = fall | outside | timeout
    segment = hit | failed
    # Changing the field in-place would invalidate visual memory. Let each
    # old-level world finish its leg before replacing the terrain on reset.
    done = failed | (hit & (s["walk_level"] != level))
    vx, vy = c*v[:, 0]+sn*v[:, 1], -sn*v[:, 0]+c*v[:, 1]
    target = cmd[:, :2].norm(dim=-1)
    err = (vx-cmd[:, 0]).square() + (vy-cmd[:, 1]).square()
    tracking = torch.exp(-err/(.18+.25*target).square())
    angular = torch.exp(-((v[:, 5]-cmd[:, 2])/.65).square())
    ratio = (old-dist)/(gait.DT*target.clamp_min(.12))
    novel = (progress/(gait.DT*target.clamp_min(.12))).clamp_max(1.)
    if not task.walk_reward_v3:
        stall = .70*(1.-ratio/.30).clamp(0., 1.)
    if task.walk_reward_v2 and not task.walk_reward_v3:
        # Preserve the signed recovery signal. Standing still or revisiting
        # the same ground cannot earn translation credit. Ease this in during
        # the gait ramp so a direction reversal can pass through zero speed.
        moving = ((target-.04)/.08).clamp(0., 1.)
        lack = (1.-novel/.30).clamp_min(0.)
        tracking = tracking * (1. - moving*lack)
        # At rest, offset even perfect heading (.35) and support (.45).
        stall = torch.lerp(stall, .85*lack, moving)
    sync = (contacts == stance).float().mean(-1)
    soles = data.site_xpos[:, task.sites]
    foot_z = soles[..., 2]-task.radii
    height_error = torch.where(stance, foot_z.abs(), (lift-foot_z).clamp_min(0.))
    rx, ry = extents(task, yaw)
    # Short-horizon body travel, including lateral motion. Measure touchdown
    # against the actual footprint. The preview never enters the actor.
    xy = soles[..., :2]
    # Neither a missed stance nor a loaded foot gets credit for lifting.
    # Actual landings retain their exact planar separation for the 1 cm gate.
    touch = s["toy_touch"]
    spatial = getattr(task, "walk_reward_v4", False)
    dynamic = getattr(task, "walk_reward_v7", False)
    if task.walk_reward_v3:
        from . import precision_reward_v3 as v3
        ref = None
        if spatial:
            # Rotate the gait reference into the same horizontal frame as the feet.
            rotation = torch.stack((c, sn, -sn, c), -1).view(-1, 2, 2)
            ref = pos[:, None] + s["ik_xy"] @ rotation
        sep, ahead, *baseline = v3.preview(s, soles, foot_z, v, rx, ry, stance, contacts, touch,
                                           reference=ref)
    else:
        future = xy + .12*v[:, None, :2]
        swing_z = foot_z.masked_fill(stance | contacts | touch, -1.) if task.walk_reward_v2 else None
        sep, ahead = clearance(torch.cat((xy, future), 1), s["layout"],
                               rx.repeat(1, 2), ry.repeat(1, 2), swing_z=swing_z).chunk(2, 1)
    events, peak = s["events"], s["peak"]
    collision = (peak > challenges.TOY_THRESHOLD) | (events > 0)
    first = collision & ~s["dirty"]
    dirty = collision | s["dirty"]
    total = s["total"] + events
    worst = torch.maximum(peak, s["worst"])
    # Require two genuine unloaded ticks. A toe touching a toy during swing is
    # not a clean landing even when it then settles on the ground beside it.
    air = s["air"]
    landed = contacts[:, :2] & (air >= 2)
    touched = s["touched"] | touch[:, :2]
    unsafe = landed & ((sep[:, :2] < .01) | touched)
    travel = s["since_landing"] + progress[:, None]
    safe = landed & ~unsafe & (travel >= .025)
    foot_reward = (safe.float() * (.55 + .45*(sep[:, :2]/.04).clamp(0., 1.))).sum(-1)
    s.update(air=torch.where(contacts[:, :2], 0, (air+1).clamp_max(3)),
             touched=touched & ~contacts[:, :2],
             since_landing=torch.where(landed, 0., travel))
    rear = touch[:, 2:]
    rear_hits = (rear & ~s["rear_active"]).sum(-1)
    s["rear_active"] = rear.clone()
    near = .28*((NEAR_RANGE-sep)/NEAR_WIDTH).clamp(0., 1.).sum(-1)
    if task.walk_reward_v3:
        movement, tracking, foot_reward, look, impact, clean_progress = v3.shape(
            s, target=target, ratio=ratio, novel=novel, tracking=tracking, foot_reward=foot_reward,
            sep=sep, ahead=ahead, collision=collision, first=first, unsafe=unsafe, rear_hits=rear_hits)
    else:
        movement = .95*novel + .55*ratio.clamp(-1., 1.) - stall
        look = .18*(((.024-ahead)/.05).clamp(0., 1.)*(~stance | contacts)).sum(-1)
        impact = (1.8*events + 1.5*first + .25*collision + .55*(peak/100.).clamp(0., 2.)
                  + .5*unsafe.sum(-1) + .5*rear_hits)
    success = hit & ~dirty
    gate = (hit & ~collision if task.walk_reward_v3 else hit).float()*1.5
    if spatial:
        from .precision_reward_v4 import corrections
        movement, tracking, clean_progress, correction, rush, shuffle, contact_extra = corrections(
            s, sep=sep, ahead=ahead, nominal_gap=baseline[0], safe=safe, landed=landed, travel=travel,
            contacts=contacts, novel=novel, target=target, actual_speed=v[:, :2].norm(dim=-1),
            first=first, collision=collision, dirty=dirty, progress=progress,
            movement=movement, tracking=tracking, clean=clean_progress)
        impact = impact + contact_extra
        foot_reward = foot_reward + correction - shuffle
        movement = movement - rush
        gate = success.float()*1.5
        if dynamic:
            from .precision_reward_v7 import wheel_bonus
            sweep_bonus = wheel_bonus(s, xy, ref, rx, ry, stance, contacts, collision, novel)
            foot_reward = foot_reward + sweep_bonus
    clean_bonus = success.float()*6.
    reward = (movement + .95*tracking + .35*angular + .45*sync + foot_reward
              - 6.*height_error.mean(-1) - 2.5*(1.-r[:, 2, 2]) - 15.*(xyz[:, 2]-.37).square()
              - .02*v[:, 3:5].square().sum(-1) - .05*action.square().mean(-1)
              - .08*(action-s["prev"]).square().mean(-1) - near - look - impact
              + gate + clean_bonus - 8.*failed)
    s["clean_distance"] = torch.where(collision, 0., s["clean_distance"] + progress)
    fraction = (1.-best/s["length"]).clamp(0., 1.)
    fov = s["wp_command"]
    metrics = dict(reward=reward, gait_match=sync, done=done, segment_done=segment, success=success,
                   timeout=timeout, fall=fall, outside=outside, arrived=hit,
                   gentle=hit & (total <= 2) & (worst <= 60.), waypoint_hit=hit,
                   waypoint_switch=hit & ~done, waypoint_error_m=dist, gate_reward=gate,
                   measured_vx_abs=vx.abs(), target_vx_abs=cmd[:, 0].abs(),
                   target_speed_mps=target, measured_speed_mps=v[:, :2].norm(dim=-1),
                   goal_outside_fov=fov[:, 0] < fov[:, 1].abs()/math.tan(math.radians(56.)),
                   blind_segment=segment & s["initial_blind"], blind_success=success & s["initial_blind"],
                   front_landings=landed.sum(-1), front_unsafe=unsafe.sum(-1), rear_hits=rear_hits,
                   distance_m=progress, clean_distance_m=s["clean_distance"],
                   toy_events=events, toy_back_events=torch.zeros_like(events), toy_peak_n=peak,
                   toy_first_hit=first, toy_near_cost=near, toy_lookahead_cost=look,
                   toy_contact_cost=impact, toy_clean_gate=clean_bonus)
    if task.walk_reward_v3:
        metrics.update(first_front=first & touch[:, :2].any(-1), first_rear=first & rear.any(-1),
                       first_body=first & s["toy_body_touch"], toy_clean_progress=clean_progress,
                       uwb_age_ms=s["uwb_age_ms"], uwb_error_mm=s["uwb_error_mm"])
    sampled = goals(task, pos, yaw, s["cap"], level)
    if spatial:
        from . import precision_memory_legs as legs
        if dynamic:
            from .precision_practice import select_path
            *sampled, returning = legs.choose_v7(level, s, success & ~done, pos, sampled,
                                                 task.speed, task.return_rng)
            practice = select_path(task, s, level, hit & ~done & ~returning, pos, yaw, sampled)
            next_goal, angle, length, seconds, blind = sampled
            origin = s["uwb_xy"]
            s["trail_tip"] = torch.where(hit[:, None], origin, s["trail_tip"])
            metrics.update(legs.return_metrics(s["return_leg"], vx, cmd[:, 0], hit, dirty,
                                               timeout, fall, outside))
            metrics["toy_wheel_sweep_bonus"] = sweep_bonus
        else:
            next_goal, angle, length, seconds, blind, returning = legs.choose(
                level, s, hit & ~done, pos, yaw, sampled, task.speed, task.return_rng)
            origin, practice = goal, False
        metrics.update(toy_adjustment=correction, toy_rush_cost=rush, toy_shuffle_cost=shuffle,
                       practice_segments=segment & s["practice_leg"], practice_wins=success & s["practice_leg"],
                       return_segments=segment & s["return_leg"], return_wins=success & s["return_leg"])
        s.update(leg_origin=torch.where(hit[:, None], origin, s["leg_origin"]),
                 practice_leg=(s["practice_leg"] & ~hit) | practice,
                 return_leg=torch.where(hit, returning, s["return_leg"]))
    else:
        next_goal, angle, length, seconds, blind = sampled
    s.update(goal=torch.where(hit[:, None], next_goal, goal), twist=cmd,
             initial_blind=torch.where(hit, blind, s["initial_blind"]),
             goal_yaw=torch.where(hit, angle, s["goal_yaw"]), length=torch.where(hit, length, s["length"]),
             best=torch.where(hit, length, best), remaining=torch.where(hit, seconds, remaining),
             dirty=dirty & ~hit, total=torch.where(hit, 0, total), worst=torch.where(hit, 0., worst),
             steps=s["steps"]+1, prev=action, speed=speed, phase=phase)
    return s, metrics, torch.where(hit, 1., fraction)
