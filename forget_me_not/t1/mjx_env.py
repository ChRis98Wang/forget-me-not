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
from . import depth, gait, mjx_task, precision
from .env import _layout, _scene, _PIT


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
        self.precision = cfg.get("precision_level") is not None
        base = _layout(np.random.default_rng(0), precision_level=precision.MAX_LEVEL if self.precision else None)
        self.layouts = np.broadcast_to(base, (count, *base.shape)).astype(np.float32)
        self.stones = np.zeros(count, bool)
        m = _scene(self.layouts[0])
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.iterations = 4
        m.opt.ls_iterations = 4
        m.opt.impratio = 10.
        self.task = mjx_task.Task(m, cfg)
        self.substeps = round(gait.DT / m.opt.timestep)
        if not np.isclose(gait.DT, self.substeps * m.opt.timestep):
            raise ValueError("The simulation step must divide the policy period")
        self.tiles = np.array([m.geom(f"tile_{i}").id for i in range(len(base))])
        self.floor = m.geom("floor").id
        self.world = m.geom_bodyid == 0
        self.feet = np.full(m.ngeom, -1, np.int32)
        for k, leg in enumerate(gait.LEGS):
            self.feet[m.geom("foot_" + leg).id] = k
        self.home = m.key("home").qpos.astype(np.float32)
        self.capacity = count * 96
        self.njmax = 576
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
                              stones=jnp.zeros(count, bool), layout=jnp.zeros(self.layouts.shape, jnp.float32))
            if self.precision:
                self.state.update(last_contacts=jnp.zeros((count, 4), bool), level=jnp.zeros(count, jnp.int32))
        self.fault_log = None
        self.iteration = self.tick = self.faults = 0
        self._reset = jax.jit(self._reset_batch)
        self._advance = jax.jit(self._step_batch)

    def _vmap(self, fn, model, data):
        axes = jax.tree.map(lambda x, base: 0 if jnp.ndim(x) == jnp.ndim(base) + 1 else None,
                            model, self.base)
        return jax.vmap(fn, in_axes=(axes, 0))(model, data)

    def _reset_batch(self, data, state, mask, layout, stones, starts, level):
        def replace(x, value=0):
            return jnp.where(mask.reshape((-1,) + (1,) * (x.ndim-1)), jnp.asarray(value, x.dtype), x)

        state = dict(jax.tree.map(replace, state), layout=layout, stones=stones)
        if self.precision:
            state["level"] = replace(state["level"], level)
        pos, half = mjx_task.terrain_boxes(layout, stones)
        # Explicitly introduce the world axis, including when nworld == ngeom.
        fields = {}
        for name in ("geom_size", "geom_pos", "geom_aabb", "geom_rbound"):
            field = getattr(self.base, name)
            fields[name] = jnp.broadcast_to(field, (self.count, *field.shape))
        model = terrain.write_box_model(self.base.replace(**fields), self.tiles, pos, half)
        floor = jnp.where(stones, _PIT, 0.)
        model = model.replace(geom_pos=model.geom_pos.at[:, self.floor, 2].set(floor))
        data = data.replace(qpos=replace(data.qpos, starts), qvel=replace(data.qvel),
                            time=replace(data.time), ctrl=replace(data.ctrl, mjx_task._f32(gait.HOME)),
                            qacc_warmstart=replace(data.qacc_warmstart))
        # Static world positions are initialized only once in Warp.
        data = terrain.write_box_geom_xpos(data, self.tiles, pos)
        data = data.replace(geom_xpos=data.geom_xpos.at[:, self.floor, 2].set(floor))
        data = self._vmap(mjx.forward, model, data)
        obs = self.task.observe(data, state, reset_mask=mask)
        return model, data, dict(state, image=obs["depth"]), obs

    def _contact(self, data):
        geom, world, valid, _, forces = foot_force._decode(data, True, self.count)
        a, b = geom.T
        first = jnp.asarray(self.world)[a]
        second = jnp.asarray(self.world)[b]
        foot = jnp.asarray(self.feet)[jnp.where(first, b, a)]
        keep = valid & (first ^ second) & (foot >= 0)
        fz = jnp.where(first, forces[:, 2], -forces[:, 2])
        # Drop inactive buffer slots instead of accumulating their zeroes on world 0.
        index = jnp.where(keep, world * 4 + foot, self.count * 4)
        loads = jnp.zeros(self.count * 4).at[index].add(fz, mode="drop")
        impl = data._impl
        hit = valid & ((a == self.floor) | (b == self.floor)) & (impl.contact__dist <= 0)
        pit = jnp.zeros(self.count, jnp.int32).at[jnp.where(hit, world, self.count)].add(1, mode="drop")
        overflow = (impl.nacon.max() > self.capacity) | (impl.nefc.max() > self.njmax)
        return loads.reshape(self.count, 4), pit > 0, overflow

    def _step_batch(self, model, data, state, action):
        spec = self.task
        bad_action = _bad(action)
        action = jnp.where(bad_action[:, None], 0., action)
        ctrl, phase, speed, stance, lift = mjx_task.targets(
            state["phase"], state["speed"], spec.command(state["stage"]), action, spec.frequency, spec.duty)

        def substep(i, carry):
            d, load, pit, overflow, flags, first = carry
            d = self._vmap(mjx.step, model, d)
            dz, hit, full = self._contact(d)
            code = _physics_flags(d, dz)
            first = jnp.where((flags == 0) & (code != 0), i+1, first)
            flags = flags | code
            # Keep invalid coordinates out of the next collision pass. The
            # regular done path resets physics, camera and recurrent state.
            failed = (flags != 0)[:, None]
            d = d.replace(qpos=jnp.where(failed, self.home, d.qpos),
                          qvel=jnp.where(failed, 0., d.qvel),
                          qacc_warmstart=jnp.where(failed, 0., d.qacc_warmstart))
            return d, load + dz, pit | hit, overflow | full, flags, first

        initial = (data.replace(ctrl=ctrl), jnp.zeros_like(lift), jnp.zeros(self.count, bool),
                   jnp.array(False), bad_action.astype(jnp.int32), jnp.zeros(self.count, jnp.int32))
        data, load, pit, overflow, flags, first = jax.lax.fori_loop(0, self.substeps, substep, initial)
        data = self._vmap(mjx.forward, model, data)
        flags = flags | _physics_flags(data, load)
        old_stage = state["stage"]
        state, metrics, progress = spec.finish(data, state, action, phase, speed, stance, lift,
                                               load / self.substeps > 2., pit)
        obs = spec.observe(data, state)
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
        return data, dict(state, image=obs["depth"]), obs, metrics, status

    def reset(self):
        return self.reset_done(np.ones(self.count, bool), self.cfg)

    def reset_done(self, done, cfg):
        # Match the CPU random stream of each robot. Only draw layouts for new episodes.
        level = cfg.get("precision_level")
        if (level is not None) != self.precision:
            raise ValueError("Cannot change precision topology during a run")
        self.stones[done] = cfg["terrain"] == "stones"
        for i in np.flatnonzero(done & self.stones):
            boxes = _layout(self.rng[i], cfg.get("difficulty", 1.), self.task.approach, level)
            self.layouts[i] = precision.padded(boxes) if self.precision else boxes
        starts = np.broadcast_to(self.home, (self.count, self.home.size)).copy()
        if self.task.stable:
            for i in np.flatnonzero(done):
                y, yaw = mjx_task.route.spawn(self.rng[i])
                starts[i, 1] = y
                starts[i, 3:7] = (np.cos(yaw/2), 0., 0., np.sin(yaw/2))
        with jax.default_device(self.device):
            self.model, self.data, self.state, obs = self._reset(
                self.data, self.state, jnp.asarray(done), jnp.array(self.layouts), jnp.array(self.stones),
                jnp.asarray(starts), jnp.asarray(level or 0, dtype=jnp.int32))
        return _torch(obs)

    def step_torch(self, action, tracker):
        with jax.default_device(self.device):
            a = jax.dlpack.from_dlpack(action.contiguous())
            self.data, self.state, obs, metrics, status = self._advance(self.model, self.data, self.state, a)
        done, timeout, fresh, reward, reverse, progress, wins, codes, first, stage, overflow = np.asarray(status).T
        if overflow.any():
            raise RuntimeError("MJX-Warp contact or constraint buffer overflow")
        invalid = np.flatnonzero(codes)
        if len(invalid):
            self.faults += len(invalid)
            for i in invalid[:8]:
                fields = [k for bit, k in enumerate(_FAULTS) if int(codes[i]) & (1 << bit)]
                event = dict(iteration=self.iteration, tick=self.tick, env=int(i),
                             terrain="stones" if self.stones[i] else "flat",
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
            obs = {k: v.at[invalid].set(0) for k, v in obs.items()}
        done = done.astype(bool)
        tracker.step_arrays(reward, done, reverse.astype(bool), progress, wins.astype(bool))
        return _torch(obs), _torch(metrics), done, timeout.astype(bool), np.flatnonzero(fresh.astype(bool) | done)

    def close(self):
        self.model = self.state = self.data = None
