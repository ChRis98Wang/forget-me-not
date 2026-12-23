"""One fixed-topology MJX-Warp batch, sharing a device with the Torch learner."""
import json
import sys

import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import numpy as np
import torch

from forget_me_not.environments.jax import foot_force, terrain
from . import challenges, depth, domain, gait, mjx_task, stair_speed, vision_dr, waypoint
from .env import _BASE_TURN, _layout, _scene, _PIT


_FAULTS = ("action", "qpos", "qvel", "qacc", "foot_load", "velocity_limit",
           "reward", "progress", "proprio", "command", "depth", "height", "velocity", "pose")


def _bad(x):
    return ~jnp.all(jnp.isfinite(x.reshape(x.shape[0], -1)), axis=1)


def _physics_flags(d, load):
    # A divergent wheel or joint can still be finite one tick before a NaN.
    return (2*_bad(d.qpos) + 4*_bad(d.qvel) + 8*_bad(d.qacc) + 16*_bad(load)
            + 32*jnp.any(jnp.abs(d.qvel) > 1000., axis=1))


def _torch(tree):
    return jax.tree.map(torch.from_dlpack, tree)


def _device(device):
    if device.type == "cpu":  # Explicit CPU test with the same Warp implementation.
        return jax.devices("cpu")[0]
    try:
        gpus = jax.devices("gpu")
    except RuntimeError as exc:
        raise ValueError("No JAX GPU backend. Run ./t1.sh install mjx and check CUDA_VISIBLE_DEVICES") from exc
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx >= len(gpus):
        raise ValueError("Torch and JAX must see the same GPU. Select it with CUDA_VISIBLE_DEVICES")
    return gpus[idx]


class WarpEnv:
    """Use MJX's Warp implementation for both forward and all physical substeps."""

    def __init__(self, count, cfg, seed, device):
        self.device = _device(device)
        self.count, self.cfg = count, dict(cfg)
        self.rng = [np.random.default_rng(seed + i) for i in range(count)]
        # Keep one topology even when the curriculum mixes old and new levels.
        self.challenge = cfg["terrain"] if cfg["terrain"] in challenges.TASKS else None
        template_rng = np.random.default_rng(0)
        boxes = (challenges.layout(self.challenge, template_rng, 1., cfg.get("approach_m", .30))
                 if self.challenge else _layout(template_rng))
        self.layouts = np.broadcast_to(boxes, (count, *boxes.shape)).astype(np.float32)
        self.stones = np.zeros(count, bool)
        preset, visual = cfg.get("dr_preset", "off"), cfg.get("vision_dr", "off")
        self.dr = domain.Episodes(count, seed, preset) if preset != "off" else None
        self.vision_steps = cfg.get("vision_steps", 0)
        self.visual = vision_dr.Episodes(count, seed, visual) if visual != "off" else None
        m = _scene(self.layouts[0], self.challenge, rolling=self.dr is not None)
        if self.dr:
            domain.validate(m)
            # Allocate friction loss constraints before Warp compiles the topology.
            m.dof_frictionloss[domain.DOF] = .01
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.iterations = 4
        m.opt.ls_iterations = 4
        m.opt.impratio = 10.
        self.task = mjx_task.Task(m, cfg)
        self.substeps = round(gait.DT / m.opt.timestep)
        if not np.isclose(gait.DT, self.substeps * m.opt.timestep):
            raise ValueError("The simulation step must divide the policy period")
        self.tiles = np.array([m.geom(f"tile_{i}").id for i in range(len(boxes))])
        self.floor = m.geom("floor").id
        self.world = m.geom_bodyid == 0
        self.toys = self.challenge == "toys"
        if self.toys:
            self.toy_id = np.full(m.ngeom, -1, np.int32)
            self.toy_id[self.tiles] = np.arange(len(boxes))
        self.feet = np.full(m.ngeom, -1, np.int32)
        for k, leg in enumerate(gait.LEGS):
            self.feet[m.geom("foot_" + leg).id] = k
        self.home = m.key("home").qpos.astype(np.float32)
        self.capacity = count * 96
        self.njmax = 640 if self.dr else 576
        self.constants = domain.WarpConstants(m, count) if self.dr else None
        self.base = mjx.put_model(m, device=self.device, impl="warp")
        template = mjx.make_data(m, device=self.device, impl="warp",
                                 naconmax=self.capacity, njmax=self.njmax)
        with jax.default_device(self.device):
            qpos = jnp.broadcast_to(template.qpos, (count, m.nq))
            # Warp's shared contact buffers must not be broadcast per environment.
            self.data = jax.vmap(lambda q: template.replace(qpos=q))(qpos)
            self.state = dict(phase=jnp.zeros(count, jnp.float32), speed=jnp.zeros(count, jnp.float32),
                              prev=jnp.zeros((count, 12), jnp.float32), steps=jnp.zeros(count, jnp.int32),
                              waited=jnp.zeros(count, jnp.int32), stage=jnp.zeros(count, jnp.int32),
                              image=jnp.zeros((count, depth.HEIGHT, depth.WIDTH), jnp.float32),
                              stones=jnp.zeros(count, bool), layout=jnp.zeros_like(jnp.asarray(self.layouts)))
            if self.task.stair_velocity:
                self.speed_rng = [stair_speed.generator(seed+i) for i in range(count)]
                self.programs = np.zeros((count, 2*stair_speed.BLOCKS, 3), np.float32)
                self.state.update(program=jnp.zeros_like(jnp.asarray(self.programs)),
                                  stage_tick=jnp.zeros(count, jnp.int32),
                                  velocity_cmd=jnp.zeros((count, 3), jnp.float32))
            if self.task.waypoint:
                self.wp_rng = [waypoint.generator(seed+i) for i in range(count)]
                self.paths = np.zeros((count, waypoint.COUNT+1, 2), np.float32)
                self.state.update(path=jnp.zeros_like(jnp.asarray(self.paths)), wp_index=jnp.ones(count, jnp.int32),
                                  wp_command=jnp.zeros((count, 5), jnp.float32),
                                  wp_cruise=jnp.full(count, self.task.speed, dtype=jnp.float32))
            if self.visual:
                self.state["camera_poses"] = jnp.zeros((count, vision_dr.max_latency(visual) + 1, 12), jnp.float32)
            if self.dr:
                self.state.update(last_ctrl=jnp.zeros((count, 12), jnp.float32),
                                  sensor=jnp.zeros((count, 30), jnp.float32),
                                  delivered=jnp.zeros((count, 30), jnp.float32))
            if self.toys:
                if self.task.toy_corridor:
                    self.state["toy_segment_hit"] = jnp.zeros(count, jnp.bool_)
                self.state.update(cooldown=jnp.zeros((count, len(boxes)), jnp.int32),
                                  events=jnp.zeros(count, jnp.int32), total=jnp.zeros(count, jnp.int32),
                                  peak=jnp.zeros(count, jnp.float32), worst=jnp.zeros(count, jnp.float32))
        self.fault_log = None
        self.iteration = self.tick = self.faults = 0
        self._reset = jax.jit(self._reset_batch)
        self._advance = jax.jit(self._step_batch)

    def _vmap(self, fn, model, data):
        axes = jax.tree.map(lambda x, base: 0 if jnp.ndim(x) == jnp.ndim(base) + 1 else None,
                            model, self.base)
        return jax.vmap(fn, in_axes=(axes, 0))(model, data)

    def _observe(self, data, state, params, visual, reset_mask=None):
        if visual is not None:
            current = jnp.concatenate((data.qpos[:, :3], data.xmat[:, self.task.base].reshape(-1, 9)), -1)
            poses = state["camera_poses"]
            if reset_mask is None:
                poses = jnp.concatenate((current[:, None], poses[:, :-1]), 1)
            else:
                poses = jnp.where(reset_mask[:, None, None], current[:, None], poses)
            state = dict(state, camera_poses=poses)
        obs = self.task.observe(data, state, visual, reset_mask=reset_mask)
        if params is not None:
            proprio, sample = domain.feedback(jnp, params, state["steps"], obs["proprio"], state["sensor"])
            if reset_mask is not None:
                # A neighbouring auto-reset must not advance the IMU FIFO twice.
                sample = jnp.where(reset_mask[:, None], sample, state["sensor"])
                proprio = proprio.at[:, :30].set(jnp.where(reset_mask[:, None], proprio[:, :30], state["delivered"]))
            state = dict(state, sensor=sample, delivered=proprio[:, :30])
            obs["proprio"] = proprio
        if self.task.waypoint:
            state = dict(state, wp_command=obs["command"])
            if self.task.adaptive_speed:
                state["wp_cruise"] = waypoint.cruise(
                    jnp, obs["command"], self.task.speed, -obs["proprio"][:, 5],
                    forward_cap=self.task.waypoint_forward_cap, previous=state["speed"])
        if self.task.stair_velocity:
            if self.task.adaptive_speed and params is not None:
                obs["command"] = self.task.direct_command(state, -obs["proprio"][:, 5])
            state = dict(state, velocity_cmd=obs["command"])
        return dict(state, image=obs["depth"]), obs

    def _reset_batch(self, data, state, mask, layout, stones, starts, velocities, params, visual, constants,
                     paths=None, programs=None):
        def replace(x, value=0):
            return jnp.where(mask.reshape((-1,) + (1,) * (x.ndim-1)), jnp.asarray(value, x.dtype), x)

        state = dict(jax.tree.map(replace, state), layout=layout, stones=stones)
        if self.task.stair_velocity:
            state.update(program=programs)
        if self.task.waypoint:
            state.update(path=paths, wp_index=replace(state["wp_index"], 1),
                         wp_cruise=replace(state["wp_cruise"], self.task.speed))
        pos, half = mjx_task.terrain_boxes(layout, stones, self.challenge)
        # Explicitly introduce the world axis, including when nworld == ngeom.
        fields = {}
        for name in ("geom_size", "geom_pos", "geom_aabb", "geom_rbound"):
            field = getattr(self.base, name)
            fields[name] = jnp.broadcast_to(field, (self.count, *field.shape))
        model = terrain.write_box_model(self.base.replace(**fields), self.tiles, pos, half)
        floor = jnp.where(stones, _PIT, 0.)
        model = model.replace(geom_pos=model.geom_pos.at[:, self.floor, 2].set(floor))
        if params is not None:
            model = model.replace(**domain.model_fields(jnp, self.base, params), **constants)
            state["last_ctrl"] = replace(state["last_ctrl"], mjx_task._f32(gait.HOME))
        data = data.replace(qpos=replace(data.qpos, starts), qvel=replace(data.qvel, velocities),
                            time=replace(data.time), ctrl=replace(data.ctrl, mjx_task._f32(gait.HOME)),
                            qacc_warmstart=replace(data.qacc_warmstart))
        # Static world positions are initialized only once in Warp.
        data = terrain.write_box_geom_xpos(data, self.tiles, pos)
        data = data.replace(geom_xpos=data.geom_xpos.at[:, self.floor, 2].set(floor))
        data = self._vmap(mjx.forward, model, data)
        state, obs = self._observe(data, state, params, visual, mask)
        return model, data, state, obs

    def _contact(self, data):
        geom, world, valid, _, forces = foot_force._decode(data, True, self.count)
        a, b = geom.T
        first = jnp.asarray(self.world)[a]
        second = jnp.asarray(self.world)[b]
        foot = jnp.asarray(self.feet)[jnp.where(first, b, a)]
        keep = valid & (first ^ second) & (foot >= 0)
        if self.toys:
            # Match native support scoring. Toy impacts are still counted below.
            keep &= (a == self.floor) | (b == self.floor)
        fz = jnp.where(first, forces[:, 2], -forces[:, 2])
        # Drop inactive buffer slots instead of accumulating their zeroes on world 0.
        index = jnp.where(keep, world * 4 + foot, self.count * 4)
        loads = jnp.zeros(self.count * 4).at[index].add(fz, mode="drop")
        impl = data._impl
        hit = valid & ((a == self.floor) | (b == self.floor)) & (impl.contact__dist <= 0)
        pit = jnp.zeros(self.count, jnp.int32).at[jnp.where(hit, world, self.count)].add(1, mode="drop")
        overflow = (impl.nacon.max() > self.capacity) | (impl.nefc.max() > self.njmax)
        per_toy = None
        if self.toys:
            # Include non-foot limbs, torso and wheel side contacts. Reduce
            # multiple contact points on each toy by peak 3D force, not sum.
            toy = jnp.asarray(self.toy_id)[jnp.where(first, a, b)]
            slots = len(self.tiles)
            index = jnp.where(valid & (first ^ second) & (toy >= 0), world*slots + toy, self.count*slots)
            mag = jnp.sqrt(jnp.sum(forces**2, -1))
            per_toy = jnp.zeros(self.count*slots).at[index].max(mag, mode="drop").reshape(self.count, slots)
        return loads.reshape(self.count, 4), pit > 0, overflow, per_toy

    def _step_batch(self, model, data, state, action, params, visual):
        spec = self.task
        bad_action = _bad(action)
        action = jnp.where(bad_action[:, None], 0., action)
        before = data.qpos[:, :2] if spec.waypoint or spec.stair_velocity else None
        if spec.stair_velocity:
            vx = state["velocity_cmd"][:, 0]
        elif spec.waypoint:
            vx = waypoint.gait_speed(jnp, state["wp_command"], state["wp_cruise"])
        else:
            vx = spec.command(state["stage"])
        recovery = waypoint.recovery(jnp, state["wp_command"]) if spec.waypoint else False
        ctrl, phase, speed, stance, lift = mjx_task.targets(
            state["phase"], state["speed"], vx, action, spec.frequency, spec.duty, recovery=recovery,
            fast=spec.waypoint_forward_cap is not None)

        def substep(i, carry):
            d, load, pit, overflow, flags, first, toy = carry
            if params is not None:
                issued = jnp.where((i < params["delay"])[:, None], state["last_ctrl"], ctrl)
                force = domain.wrench(jnp, params, state["steps"] * self.substeps + i)
                d = d.replace(ctrl=issued, xfrc_applied=d.xfrc_applied.at[:, spec.base].set(force))
            d = self._vmap(mjx.step, model, d)
            dz, hit, full, forces = self._contact(d)
            if self.toys:
                cooldown, events, peak = toy
                cooldown, new = challenges.contact_events(jnp, cooldown, forces, self.substeps)
                toy = (cooldown, events + new, jnp.maximum(peak, forces.max(-1)))
            code = _physics_flags(d, dz)
            first = jnp.where((flags == 0) & (code != 0), i+1, first)
            flags = flags | code
            # Keep invalid coordinates out of the next collision pass. The
            # regular done path resets physics, camera and recurrent state.
            failed = (flags != 0)[:, None]
            d = d.replace(qpos=jnp.where(failed, self.home, d.qpos),
                          qvel=jnp.where(failed, 0., d.qvel),
                          qacc_warmstart=jnp.where(failed, 0., d.qacc_warmstart))
            return d, load + dz, pit | hit, overflow | full, flags, first, toy

        toy = (state["cooldown"], jnp.zeros_like(state["events"]), jnp.zeros_like(state["peak"])) if self.toys else None
        initial = (data.replace(ctrl=ctrl), jnp.zeros_like(lift), jnp.zeros(self.count, bool),
                   jnp.array(False), bad_action.astype(jnp.int32), jnp.zeros(self.count, jnp.int32), toy)
        data, load, pit, overflow, flags, first, toy = jax.lax.fori_loop(0, self.substeps, substep, initial)
        if self.toys:
            state = dict(state, cooldown=toy[0], events=toy[1], peak=toy[2])
            flags |= 16*~jnp.isfinite(toy[2])
        if params is not None:
            state = dict(state, last_ctrl=ctrl)
            data = data.replace(xfrc_applied=jnp.zeros_like(data.xfrc_applied))
        data = self._vmap(mjx.forward, model, data)
        flags = flags | _physics_flags(data, load)
        old_stage = state["stage"]
        state, metrics, progress = spec.finish(data, state, action, phase, speed, stance, lift,
                                               load / self.substeps > 2., pit, before)
        state, obs = self._observe(data, state, params, visual)
        flags |= 64*~jnp.isfinite(metrics["reward"]) + 128*~jnp.isfinite(progress)
        for bit, key in enumerate(_FAULTS[8:], 8):
            flags |= (1 << bit)*_bad(obs[key])
        failed = flags != 0
        # Distinct terminal cause, no bootstrap, no success or fall double count.
        metrics = {k: jnp.where(failed, -8. if k == "reward" else k == "done", v)
                   for k, v in metrics.items()}
        metrics["numeric_reset"] = failed
        progress = jnp.where(failed, 0., progress)
        # One small host transfer for the existing episode tracker and asynchronous camera scheduler.
        status = jnp.stack((metrics["done"], metrics["timeout"], obs["fresh"], metrics["reward"],
                            jnp.where(failed, old_stage, state["stage"]) == 2, progress, metrics["success"],
                            flags, first, old_stage,
                            jnp.broadcast_to(overflow, (self.count,))), -1)
        if self.toys:
            status = jnp.concatenate((status, metrics["arrived"][:, None], metrics["gentle"][:, None]), axis=1)
        return data, state, obs, metrics, status

    def reset(self):
        return self.reset_done(np.ones(self.count, bool), self.cfg)

    def reset_done(self, done, cfg):
        # Match the CPU random stream of each robot. Only draw layouts for new episodes.
        if self.challenge:
            if cfg["terrain"] != self.challenge:
                raise ValueError("Changing MJX terrain family requires a new stream")
            for i in np.flatnonzero(done):
                self.layouts[i] = challenges.layout(self.challenge, self.rng[i], cfg.get("difficulty", 1.), self.task.approach)
        self.stones[done] = cfg["terrain"] == "stones"
        for i in np.flatnonzero(done & self.stones):
            self.layouts[i] = _layout(self.rng[i], cfg.get("difficulty", 1.), self.task.approach)
        starts = np.broadcast_to(self.home, (self.count, self.home.size)).copy()
        if self.task.stable:
            for i in np.flatnonzero(done):
                y, yaw = mjx_task.route.spawn(self.rng[i])
                starts[i, 1] = y
                starts[i, 3:7] = (np.cos(yaw/2), 0., 0., np.sin(yaw/2))
        if self.task.stair_velocity:
            for i in np.flatnonzero(done):
                self.programs[i] = stair_speed.sample(self.speed_rng[i], self.task.speed, self.task.fixed_speed)
        if self.task.waypoint:
            turn = (self.task.turn if self.challenge else
                    _BASE_TURN + (self.task.approach if cfg["terrain"] == "stones" else 0.))
            for i in np.flatnonzero(done):
                self.paths[i] = waypoint.make_path(cfg["terrain"], turn, self.layouts[i], self.wp_rng[i])
        params = self.dr.reset(done) if self.dr else None
        visual = self.visual.reset(done, self.vision_steps) if self.visual else None
        velocities = domain.initial(params, starts) if self.dr else 0.
        constants = self.constants.reset(done, params) if self.dr else None
        with jax.default_device(self.device):
            self.params = jax.tree.map(jnp.array, params)
            self.optics = jax.tree.map(jnp.array, visual)
            self.model, self.data, self.state, obs = self._reset(
                self.data, self.state, jnp.asarray(done), jnp.array(self.layouts), jnp.array(self.stones),
                jnp.asarray(starts), jnp.asarray(velocities), self.params, self.optics, jax.tree.map(jnp.array, constants),
                jnp.array(self.paths) if self.task.waypoint else None,
                jnp.array(self.programs) if self.task.stair_velocity else None)
        return _torch(obs)

    def step_torch(self, action, tracker):
        with jax.default_device(self.device):
            a = jax.dlpack.from_dlpack(action.contiguous())
            self.data, self.state, obs, metrics, status = self._advance(
                self.model, self.data, self.state, a, self.params, self.optics)
        self.vision_steps += 1
        done, timeout, fresh, reward, reverse, progress, wins, codes, first, stage, overflow, *toy_stats = np.asarray(status).T
        if overflow.any():
            raise RuntimeError("MJX-Warp contact or constraint buffer overflow")
        invalid = np.flatnonzero(codes)
        if len(invalid):
            self.faults += len(invalid)
            for i in invalid[:8]:
                fields = [k for bit, k in enumerate(_FAULTS) if int(codes[i]) & (1 << bit)]
                event = dict(iteration=self.iteration, tick=self.tick, env=int(i),
                             terrain=self.challenge or ("stones" if self.stones[i] else "flat"),
                             stage=("out", "wait", "back")[int(stage[i])], fields=fields,
                             first_substep=int(first[i]), affected=len(invalid))
                print("MJX numeric fault", json.dumps(event), file=sys.stderr, flush=True)
                if self.fault_log is not None:
                    with self.fault_log.open("a") as log:
                        print(json.dumps(event), file=log)
            if np.any(codes.astype(np.int32) & 1):
                raise FloatingPointError("Non-finite policy action before MJX step")
            if self.faults > max(2, self.count // 100):
                raise FloatingPointError("Too many MJX numeric faults in one rollout")
            # Other rows may need timeout bootstrapping before reset_done.
            obs = {k: v.at[invalid].set(jnp.zeros((), dtype=v.dtype)) for k, v in obs.items()}
        done = done.astype(bool)
        tracker.step_arrays(reward, done, reverse.astype(bool), progress, wins.astype(bool),
                            *(x.astype(bool) for x in toy_stats))
        return _torch(obs), _torch(metrics), done, timeout.astype(bool), np.flatnonzero(fresh.astype(bool) | done)

    def close(self):
        self.model = self.state = self.data = self.params = self.optics = self.constants = None
