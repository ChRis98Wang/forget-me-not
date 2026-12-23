"""Pure batched JAX operations shared by the MJX-Warp task and parity tests."""
import math

import jax
import jax.numpy as jnp
import numpy as np

from .toy_map import toy_heights
from . import challenges, depth, gait, route, stair_speed, vision_dr, waypoint
from .tof_reduce import reduce_depth
from .env import _BASE_TURN, _CAMERA_STEPS, _GRID, _PIT, _RADII


def _f32(x):
    return jnp.asarray(x, dtype=jnp.float32)


def terrain_boxes(layout, stones, challenge=None):
    """Fixed topology. Hide the boxes below the plane on flat worlds."""
    top = layout[..., 4]
    if challenge:
        z = jnp.where(top > 0, top*.5, -2.)
        half = jnp.where(top > 0, top*.5, .01)
        return (jnp.concatenate((layout[..., :2], z[..., None]), -1),
                jnp.concatenate((layout[..., 2:4], half[..., None]), -1))
    z = jnp.where(stones[:, None], (top + _PIT) * .5, -2.)
    pos = jnp.concatenate((layout[..., :2], z[..., None]), -1)
    half = jnp.concatenate((layout[..., 2:4], ((top - _PIT) * .5)[..., None]), -1)
    return pos, half


def ground(xy, layout, stones, challenge=None):
    inside = jnp.all(jnp.abs(xy[:, :, None] - layout[:, None, :, :2]) <= layout[:, None, :, 2:4], -1)
    if challenge:
        return jnp.maximum(0., jnp.where(inside, layout[:, None, :, 4], 0.).max(-1))
    height = jnp.where(inside, layout[:, None, :, 4], _PIT).max(-1)
    return jnp.where(stones[:, None], height, 0.)


def camera(xyz, rotation, layout, stones, mount, rays, challenge=None, pitch_delta=None, optical_rotation=None):
    """First ray hit on plane or any box, in optical Z metres (unnormalized rays)."""
    origin = xyz + jnp.einsum("bij,bj->bi", rotation, jnp.broadcast_to(mount, xyz.shape))
    if optical_rotation is not None:
        # Rotate the optical axes after locating the mount in BASELINK.
        rotation = rotation @ optical_rotation
    elif pitch_delta is not None:
        # Rotate the optical axes about body Y without rotating the mount.
        a = jnp.deg2rad(pitch_delta)[:, None]
        c, s = jnp.cos(a), jnp.sin(a)
        x, y, z = rotation[:, :, 0], rotation[:, :, 1], rotation[:, :, 2]
        rotation = jnp.stack((c*x - s*z, y, s*x + c*z), -1)
    direction = jnp.einsum("bij,pj->bpi", rotation, rays)
    dz = direction[..., 2]
    plane = jnp.where(stones, _PIT, 0.)
    floor_hit = (plane - origin[:, 2])[:, None] / jnp.minimum(dz, -1.e-9)
    # Match the 5 m half extents used by mj_multiRay for the T1 floor.
    point = origin[:, None, :2] + direction[..., :2] * floor_hit[..., None]
    visible = jnp.all(jnp.abs(point) <= (12. if challenge else 5.), axis=-1)
    z = jnp.where((dz < 0) & (floor_hit > 0) & visible, floor_hit, depth.FAR)
    pos, radius = terrain_boxes(layout, stones, challenge)
    inv = 1. / jnp.where(jnp.abs(direction) < 1.e-9, 1.e-9, direction)

    def visit(i, best):
        # Keep one image-sized intermediate instead of a [B, H, W, boxes, 3] tensor.
        offset = pos[:, i] - origin
        t1 = (offset - radius[:, i])[:, None] * inv
        t2 = (offset + radius[:, i])[:, None] * inv
        near = jnp.minimum(t1, t2).max(-1)
        far = jnp.maximum(t1, t2).min(-1)
        hit = jnp.where(near > 0, near, far)
        visible_box = (layout[:, i, 4] > 0) if challenge else stones
        return jnp.where(visible_box[:, None] & (far >= near) & (hit > 0), jnp.minimum(best, hit), best)

    if challenge:
        # Active toy boxes occupy a prefix, even across async level changes.
        count = (layout[..., 4] > 0).sum(-1).max() if challenge == "toys" else layout.shape[1]
        z = jax.lax.fori_loop(0, count, visit, z)
    else:
        z = jax.lax.cond(jnp.any(stones), lambda v: jax.lax.fori_loop(0, layout.shape[1], visit, v),
                         lambda v: v, z)
    if rays.shape[0] == depth.V25_HEIGHT * depth.V25_WIDTH:
        # A foreground hit below the sensor range occludes the background.
        z = jnp.where((z >= depth.NEAR) & (z < depth.FAR), z, depth.FAR)
        return z.reshape(-1, depth.V25_HEIGHT, depth.V25_WIDTH)
    return jnp.clip(z, depth.NEAR, depth.FAR).reshape(-1, depth.HEIGHT, depth.WIDTH)


def _capture_due(due, cached, expose):
    """Compact fresh world IDs on device and bound full-resolution temporaries."""
    n = due.shape[0]
    chunk = min(n, 32)
    size = ((n + chunk - 1) // chunk) * chunk
    ids = jnp.nonzero(due, size=size, fill_value=n)[0]

    def capture(i, images):
        dst = jax.lax.dynamic_slice_in_dim(ids, i * chunk, chunk)
        # Duplicate a valid row in the partial batch. Discard its padded writes.
        frames = expose(jnp.where(dst < n, dst, dst[0]))
        return images.at[dst].set(frames, mode="drop")

    return jax.lax.fori_loop(0, (due.sum() + chunk - 1) // chunk, capture, cached)


def targets(phase, speed, vx, action, frequency, duty, recovery=False, *, fast=False):
    """Batched counterpart of gait.advance, clock, reference and targets."""
    speed = gait.ramp(jnp, speed, vx, fast)
    speed = jnp.where(jnp.abs(speed) < 1.e-7, 0., speed)
    if fast:
        frequency = gait.cadence(jnp, speed, frequency)
    moving = (speed != 0.) | recovery
    phase = jnp.where(moving, (phase + frequency * gait.DT) % 1., phase)
    u = (phase[:, None] + _f32(gait._OFFSETS) - .5 * (duty - .5)) % 1.
    t = jnp.clip(u / (1. - duty), 0., 1.)
    stance = u >= 1. - duty
    progress = jnp.where(stance, (1. - u) / duty, t * t * (3. - 2. * t))
    scale = jnp.minimum(jnp.abs(speed) / .2, 1.)[:, None]
    lift_scale = jnp.maximum(scale, gait.RECOVERY_LIFT * jnp.asarray(recovery)[..., None])
    lift = jnp.where(stance, 0., .079 * lift_scale * jnp.sin(jnp.pi * t)**2)
    stride = jnp.clip(jnp.where(speed > 0., 2., 1.) * speed * duty / frequency, -.18, .18)
    dx = _f32(gait._X) - .055 * scale + (progress - .5) * stride[:, None]
    dz = _f32(gait._HEIGHT) - lift
    thigh, shank = _f32(gait._THIGH), _f32(gait._SHANK)
    cosine = (dx**2 + dz**2 - thigh**2 - shank**2) / (2 * thigh * shank)
    knee = -jnp.arccos(jnp.clip(cosine, -.999, .999))
    pitch = jnp.arctan2(-dx, dz) - jnp.arctan2(shank*jnp.sin(knee), thigh + shank*jnp.cos(knee))
    reference = jnp.stack((jnp.zeros_like(pitch), pitch, knee - _f32(gait._BIAS)), -1).reshape(-1, 12)
    ctrl = jnp.where(moving[:, None], reference, _f32(gait.HOME)) + _f32(gait.SCALE) * action
    ctrl = jnp.clip(ctrl, _f32(gait.LIMITS[:, 0]), _f32(gait.LIMITS[:, 1]))
    return ctrl, phase, speed, stance | ~moving[:, None], lift




class Task:
    def __init__(self, m, cfg):
        from .env import T1Env
        spec = T1Env(**cfg)
        self.frequency, self.duty, self.speed = spec.frequency, spec.duty, spec.speed
        self.approach = cfg.get("approach_m", .30)
        self.challenge, self.turn = spec.challenge, spec.turn
        self.wait = spec.wait_steps
        self.limits = np.array([self.wait + math.ceil((4*turn/self.speed + 2)/gait.DT)
                                for turn in (_BASE_TURN, _BASE_TURN + self.approach)], np.int32)
        if self.challenge:
            self.limits[:] = spec.max_steps
        self.stable = spec.stable
        self.stair_velocity, self.fixed_speed = spec.stair_velocity, spec.fixed_speed
        self.waypoint = spec.command_mode == "waypoint"
        self.adaptive_speed = spec.adaptive_speed
        self.waypoint_forward_cap = spec.waypoint_forward_cap
        self.toy_corridor = spec.toy_corridor
        self.route_guard = spec.route_guard
        self.forward_cap, self.reverse_cap = spec.forward_cap, spec.reverse_cap
        self.mount, self.pitch = spec.mount, spec.pitch_deg
        self.v25 = cfg.get("vision_dr") == "v25"
        rays, lengths = depth._rays(0. if self.v25 else self.pitch, camera=spec.camera, raw=True)
        self.rays = rays * lengths[:, None]
        joints = m.actuator_trnid[:, 0]
        self.q, self.qd = m.jnt_qposadr[joints].copy(), m.jnt_dofadr[joints].copy()
        self.base = m.body("BASELINK").id
        self.sites = np.array([m.site("sole_" + leg).id for leg in gait.LEGS])

    def command(self, stage):
        return (1 - stage).astype(jnp.float32) * self.speed  # 0 out, 1 wait, 2 return

    def direct_command(self, task, upright):
        return stair_speed.command(jnp, task["program"], task["stage"], task["stage_tick"],
                                   adaptive=self.adaptive_speed, upright=upright,
                                   forward_cap=self.forward_cap, reverse_cap=self.reverse_cap)

    def observe(self, data, task, visual=None, *, reset_mask=None):
        r = data.xmat[:, self.base].reshape(-1, 3, 3)
        xyz, v = data.qpos[:, :3], data.qvel
        yaw = jnp.arctan2(r[:, 1, 0], r[:, 0, 0])
        layout, stones = task["layout"], task["stones"]
        if self.challenge == "toys":
            surface = toy_heights(jnp, xyz, yaw, layout)
        else:
            c, s = jnp.cos(yaw)[:, None], jnp.sin(yaw)[:, None]
            gx, gy = _f32(_GRID).T
            xy = jnp.stack((c*gx - s*gy, s*gx + c*gy), -1) + xyz[:, None, :2]
            surface = ground(xy, layout, stones, self.challenge)
        height = surface + .4 - xyz[:, 2:3]
        phi = (2 * jnp.pi * task["phase"])[:, None]
        p = jnp.concatenate((v[:, 3:6], -r[:, 2], data.qpos[:, self.q] - _f32(gait.HOME),
                             v[:, self.qd], task["prev"], jnp.sin(phi), jnp.cos(phi)), -1)
        fresh = task["steps"] % _CAMERA_STEPS == 0

        def expose(ids):
            mount, pitch, origin, rotation = _f32(self.mount), None, xyz[ids], r[ids]
            optical_rotation = None
            if visual is not None:
                params = jax.tree.map(lambda value: value[ids], visual)
                # Use the world-specific pose at exposure time on the static terrain.
                pose = task["camera_poses"][ids, params["latency"]]
                origin, rotation = pose[:, :3], pose[:, 3:].reshape(-1, 3, 3)
                mount = mount + params["mount"]
                total_pitch = jnp.clip(self.pitch + params["pitch"], -90., 90.)
                if self.v25:
                    optical_rotation = depth.rotation(jnp, params["roll"], total_pitch, params["yaw"])
                else:
                    pitch = total_pitch - self.pitch
            elif self.v25:
                pitch = jnp.full(ids.shape, self.pitch, jnp.float32)
            raw = camera(origin, rotation, layout[ids], stones[ids], mount, _f32(self.rays),
                         self.challenge, pitch, optical_rotation)
            # V25 applies artifacts on the raw grid and reduces once in corrupt().
            image = raw if self.v25 and visual is not None else reduce_depth(jnp, raw)
            if visual is not None:
                image = vision_dr.corrupt(jnp, params, task["steps"][ids], image, task["image"][ids])
            return image

        # During a partial reset the other fresh rows already exposed this tick.
        due = fresh if reset_mask is None else fresh & reset_mask
        image = _capture_due(due, task["image"], expose)
        if self.waypoint:
            limit = jnp.where(stones, self.limits[1], self.limits[0])
            cmd = waypoint.command(jnp, task["path"], task["wp_index"], task["stage"],
                                   xyz[:, :2], yaw, (limit-task["steps"])*gait.DT)
        elif self.stair_velocity:
            cmd = self.direct_command(task, r[:, 2, 2])
        else:
            cmd = jnp.zeros_like(xyz).at[:, 0].set(self.command(task["stage"]))
            if self.stable:
                cmd = route.command(jnp, cmd[:, 0], xyz[:, 1], yaw)
        return dict(proprio=p, command=cmd, depth=image, fresh=fresh, height=height,
                    velocity=jnp.einsum("bji,bj->bi", r, v[:, :3]),
                    pose=jnp.concatenate((xyz, yaw[:, None]), -1))

    def finish(self, data, task, action, phase, speed, stance, lift, contacts, pit, before=None):
        x, y, z = data.qpos[:, :3].T
        r = data.xmat[:, self.base].reshape(-1, 3, 3)
        stones, stage = task["stones"], task["stage"]
        turn = self.turn if self.challenge else _BASE_TURN + jnp.where(stones, self.approach, 0.)
        if self.challenge in challenges.STAIRS:
            probes = data.qpos[:, None, :2] + _f32([[-.18, 0.], [.18, 0.]])
            z -= ground(probes, task["layout"], stones, self.challenge).mean(-1)
        fall = (z < .205) | (r[:, 2, 2] < .62) | (stones & pit)
        exits = route.exits(jnp, x, y, r[:, 0, 0], turn, stage)
        outside = exits["outside"]
        extra = {}
        if self.waypoint:
            path, index = task["path"], task["wp_index"]
            motion, cross, heading, shaping = waypoint.tracking(
                jnp, path, index, stage, before, data.qpos[:, :2], r, data.qvel, task["wp_cruise"],
                challenge=bool(self.challenge), toy_corridor=self.toy_corridor, route_guard=self.route_guard)
            stage, next_index, waited, home, hit, distance = waypoint.advance(
                jnp, path, index, stage, task["waited"], self.wait, data.qpos[:, :2], data.qvel, r[:, 0, 0])
            task = dict(task, wp_index=next_index)
            extra.update(waypoint_hit=hit & ~(fall | outside), waypoint_switch=next_index != index,
                         waypoint_error_m=distance)
        else:
            waited = task["waited"] + (stage == 1)
            if self.challenge:
                waited = challenges.dwell(jnp, task["waited"], stage == 1, self.wait, data.qvel)
            stage = jnp.where((stage == 0) & (x >= turn), 1 if self.wait else 2,
                              jnp.where((stage == 1) & (waited >= self.wait), 2, stage))
            home = (stage == 2) & (jnp.abs(x) <= .08) & (jnp.abs(y) < .22) & (r[:, 0, 0] > .85)
            cross, heading = y, r[:, 0, 0]
            if self.stair_velocity:
                motion, shaping, tracking = stair_speed.tracking(
                    jnp, task["velocity_cmd"], r, data.qvel, travel_vx=(x-before[:, 0])/gait.DT)
                extra.update(tracking)
                task = dict(task, stage_tick=jnp.where(stage == task["stage"], task["stage_tick"]+1, 0))
            else:
                vx = self.command(task["stage"])
                v = data.qvel[:, :3] if self.stable else jnp.einsum("bji,bj->bi", r, data.qvel[:, :3])
                motion = jnp.exp(-((v[:, 0] - vx)/.2)**2 - (v[:, 1]/.22)**2)
                if self.stable:
                    shaping = route.shaping(jnp, vx, y, r[:, 0, 0], data.qvel[:, :3])
        success = home & ~(fall | outside)
        term = fall | outside | success
        steps = task["steps"] + 1
        timeout = (steps >= jnp.where(stones, self.limits[1], self.limits[0])) & ~term
        if self.waypoint:
            extra.update(waypoint.timeouts(timeout, task["stage"], index, cross))
        sync = (contacts == stance).mean(-1)
        soles = data.site_xpos[:, self.sites]
        floor = (0. if self.challenge == "toys" else
                 ground(soles[..., :2], task["layout"], stones, self.challenge))
        error = soles[..., 2] - _f32(_RADII) - jnp.maximum(floor, -.02) - lift
        if self.challenge:
            error = jnp.where(stance, error, jnp.minimum(error, 0.))
        reward = (1.4*motion + .9*sync - 7.*jnp.abs(error).mean(-1)
                  - 2.5*(1-r[:, 2, 2]) - 15*(z-.37)**2
                  - .035*(data.qvel[:, 3:6]**2).sum(-1) - .1*(action**2).mean(-1)
                  - .08*((action-task["prev"])**2).mean(-1) - 1.5*cross**2 + .35*heading
                  - 8.*(fall | outside) + (2.65*.99/.01 + 10.)*success)
        if self.stable:
            reward += shaping + .45*99*success
        if self.challenge and (self.waypoint or self.stair_velocity):
            vx = (waypoint.gait_speed(jnp, task["wp_command"], task["wp_cruise"]) if self.waypoint
                  else task["velocity_cmd"][:, 0])
            extra.update(challenges.route_events(jnp, task["stage"], stage, hit if self.waypoint else False,
                                                 home, fall | outside, timeout, vx, data.qvel, r))
            reward += extra["gate_reward"]
        progress = jnp.where(stage == 2, 1 + jnp.maximum(0., turn-x)/(turn-.08),
                             jnp.where(stage == 1, 1., x/turn))
        if self.challenge == "toys":
            events, peak = task["events"], task["peak"]
            total = task["total"] + events
            worst = jnp.maximum(task["worst"], peak)
            arrived = success
            success = arrived & (total == 0)
            first_hit = (events > 0) & (task["total"] == 0)
            gate = extra.get("gate_reward", 0.*peak)
            segment_hit = None
            if self.toy_corridor:
                segment_hit, next_hit = challenges.toy_segment(task["toy_segment_hit"], events, peak, gate)
                task = dict(task, toy_segment_hit=next_hit)
            adjustment, terms = challenges.toy_reward(
                jnp, soles, task["layout"], events, peak, first_hit, r[:, :2, 0],
                task["stage"], total, arrived, gate,
                toy_corridor=self.toy_corridor, segment_hit=segment_hit)
            reward += adjustment
            extra.update(terms, toy_first_hit=first_hit)
            extra.update(arrived=arrived, gentle=arrived & (total <= 2) & (worst <= 60.),
                         toy_events=events, toy_back_events=events*(task["stage"] == 2), toy_peak_n=peak)
            task = dict(task, total=total, worst=worst)
        metrics = dict(**extra, reward=reward, timeout=timeout, done=term | timeout,
                       success=success, fall=fall, gait_match=sync, **exits)
        task = dict(task, stage=stage, waited=waited, steps=steps, prev=action, speed=speed, phase=phase)
        return task, metrics, jnp.clip(progress / 2., 0., 1.)
