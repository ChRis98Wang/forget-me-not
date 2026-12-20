"""Isaac Lab 3.1 vector environment for the original T1 recurrent PPO stream."""
import json
import sys
from contextlib import contextmanager

import numpy as np
import torch
import warp as wp

from . import challenges, depth, domain, gait, lab_rays, lab_task, lab_tof, route, stair_speed, waypoint
from .env import _BASE_TURN, _CAMERA_STEPS, _layout, _scene
from .lab_physics import Physics


@contextmanager
def _device(device):
    with wp.ScopedDevice(str(device)):
        if device.type == "cuda":
            with wp.ScopedStream(wp.stream_from_torch(torch.cuda.current_stream(device)), sync_enter=False):
                yield
        else:
            yield


class LabEnv:
    """50 Hz batched rollout with partial reset and 10 Hz per-lane exposures."""

    def __init__(self, count, cfg, seed, device, *, lab_tof_mode="v25", graph=True):
        wp.init()
        self.device = torch.device(device)
        self.count, self.cfg = count, cfg.copy()
        self.iteration = self.tick = self.faults = 0
        self.fault_log = None
        self.challenge = cfg["terrain"] if cfg["terrain"] in challenges.TASKS else None
        self.toys = self.challenge == "toys"
        self.enhanced = lab_tof_mode == "enhanced"
        if lab_tof_mode not in ("v25", "enhanced") or cfg.get("camera") != "tof_v25":
            raise ValueError("Isaac Lab T1 requires the fixed tof_v25 camera")
        visual, preset = cfg.get("vision_dr", "off"), cfg.get("dr_preset", "off")
        if visual not in ("v25", "off"):
            raise ValueError("Use --vision-dr v25 or off for Isaac Lab T1")
        self.vision_steps = cfg.get("vision_steps", 0)
        self.visual = lab_tof.ActiveToF(count, seed, device, self.enhanced) if visual == "v25" else None
        self.dr = domain.Episodes(count, seed, preset) if preset != "off" else None
        self.rng = [np.random.default_rng(seed+i) for i in range(count)]
        rng = np.random.default_rng(0)
        boxes = (challenges.layout(self.challenge, rng, 1., cfg.get("approach_m", .5))
                 if self.challenge else _layout(rng))
        self.layouts = np.broadcast_to(boxes, (count, *boxes.shape)).astype(np.float32)
        self.stones = np.zeros(count, bool)
        self.ticks = np.zeros(count, np.int64)
        m = _scene(boxes, self.challenge, rolling=self.dr is not None)
        if self.dr:
            m.dof_frictionloss[domain.DOF] = .01
        self.task = lab_task.Task(m, cfg, device)
        self.home = m.key("home").qpos.astype(np.float32)
        with _device(self.device):
            self.physics = Physics(m, count, self.device, self.challenge, self.dr, graph)
        self.state = {}

        def allocate(dtype, **shapes):
            for k, shape in shapes.items():
                self.state[k] = torch.zeros((count, *shape), dtype=dtype, device=device)

        allocate(torch.float32, phase=(), speed=(), prev=(12,), last_ctrl=(12,))
        allocate(torch.int32, steps=(), waited=(), stage=())
        if self.task.waypoint:
            self.wp_rng = [waypoint.generator(seed+i) for i in range(count)]
            self.paths = np.zeros((count, waypoint.COUNT+1, 2), np.float32)
            allocate(torch.int32, wp_index=())
        if self.task.stair_velocity:
            self.speed_rng = [stair_speed.generator(seed+i) for i in range(count)]
            self.programs = np.zeros((count, 2*stair_speed.BLOCKS, 3), np.float32)
            allocate(torch.int32, stage_tick=())
        if self.toys:
            allocate(torch.int32, cooldown=(len(boxes),), events=(), total=())
            allocate(torch.float32, peak=(), worst=())
        if self.dr:
            self.sensor = torch.zeros((count, 30), device=device)
            self.delivered = torch.zeros_like(self.sensor)
            self.scales = torch.tensor(domain.NOISE_STD, device=device)
            self.channels = torch.arange(30, device=device, dtype=torch.int32) * 0x85EBCA6B
        self.poses = torch.zeros((count, 7, 12), device=device)
        self.image = torch.full((count, depth.HEIGHT, depth.WIDTH), depth.FAR, device=device)

    def tensor(self, x, dtype=None):
        return torch.as_tensor(x, device=self.device, dtype=dtype)

    def reset(self):
        return self.reset_done(np.ones(self.count, bool), self.cfg)

    def reset_done(self, done, cfg):
        if self.challenge != (cfg["terrain"] if cfg["terrain"] in challenges.TASKS else None):
            raise ValueError("A change in terrain family requires a new Isaac Lab stream")
        lanes = np.flatnonzero(done)
        ids = self.tensor(lanes)
        self.stones[done] = cfg["terrain"] == "stones"
        self.ticks[done] = 0
        task, s = self.task, self.state
        starts = np.broadcast_to(self.home, (self.count, len(self.home))).copy()
        for i in lanes:
            if self.challenge:
                self.layouts[i] = challenges.layout(self.challenge, self.rng[i], cfg["difficulty"], task.approach)
            elif self.stones[i]:
                self.layouts[i] = _layout(self.rng[i], cfg["difficulty"], task.approach)
            if task.stable:
                y, yaw = route.spawn(self.rng[i])
                starts[i, 1] = y
                starts[i, 3:7] = (np.cos(yaw/2), 0., 0., np.sin(yaw/2))
            if task.stair_velocity:
                self.programs[i] = stair_speed.sample(self.speed_rng[i], task.speed, task.fixed_speed)
            if task.waypoint:
                turn = task.turn if self.challenge else _BASE_TURN + (task.approach if self.stones[i] else 0.)
                self.paths[i] = waypoint.make_path(cfg["terrain"], turn, self.layouts[i], self.wp_rng[i])
        # Replace rows out of place. Previous commands/residuals may still
        # belong to earlier PPO ticks and must never be changed on reset.
        for k in ("steps", "stage", "waited", "phase", "speed", "prev", "cooldown",
                  "events", "peak", "total", "worst", "stage_tick"):
            if k in s:
                s[k] = s[k].index_fill(0, ids, 0)
        s["last_ctrl"] = s["last_ctrl"].index_copy(0, ids, task.home.expand(len(ids), -1))
        s.update(layout=self.tensor(self.layouts), stones=self.tensor(self.stones))
        if task.waypoint:
            s.update(path=self.tensor(self.paths), wp_index=s["wp_index"].index_fill(0, ids, 1))
        if task.stair_velocity:
            s.update(program=self.tensor(self.programs))
        v = self.visual.reset(done, self.vision_steps) if self.visual else None
        pitch = task.pitch + (v["pitch"] if v else 0.)
        r = depth.rotation(np, v["roll"] if v else 0., np.clip(pitch, -90., 90.), v["yaw"] if v else 0.)
        self.optical = self.tensor(r, torch.float32).expand(self.count, 3, 3)
        self.mount = self.tensor(task.mount + (v["mount"] if v else 0.), torch.float32).expand(self.count, 3)
        p = self.dr.reset(done) if self.dr else None
        self.params = None
        if p:
            keys = ("delay", "feedback_delay", "sensor_bias", "wrench", "push_tick")
            self.params = {k: self.tensor(p[k]) for k in keys}
            self.params["key"] = self.tensor(p["key"].view(np.int32))
        vel = domain.initial(p, starts) if p else np.zeros((self.count, 20), np.float32)
        with _device(self.device):
            data = self.physics.reset(done, ids, s, starts, vel, p)
        return self._observe(data, ids, reset=True)

    def _feedback(self, p, ids, reset):
        par, steps = self.params, self.state["steps"]
        h = (par["key"] ^ steps * 0x9E3779B9)[:, None] ^ self.channels
        noise = (((lab_tof._mix(h) >> 8) & 0xffffff).float() * (2./2**24) - 1.) * 1.7320508
        sample = p[:, :30] + par["sensor_bias"] + noise * self.scales
        sample[:, 3:6] = torch.nn.functional.normalize(sample[:, 3:6], eps=1.e-6)
        if reset:
            self.sensor[ids] = sample[ids]
            self.delivered[ids] = sample[ids]
        else:
            delay = (steps > 0) & (par["feedback_delay"] > 0)
            self.delivered = torch.where(delay[:, None], self.sensor, sample)
            self.sensor = sample
        return torch.cat((self.delivered, p[:, 30:]), -1)

    def _observe(self, data, ids, reset=False):
        s, task = self.state, self.task
        obs = task.observe(data, s)
        if self.params is not None:
            obs["proprio"] = self._feedback(obs["proprio"], ids, reset)
        if task.waypoint:
            s.update(wp_command=obs["command"], wp_cruise=task.cruise(s, obs))
        if task.stair_velocity:
            if task.adaptive_speed and self.params is not None:
                obs["command"] = task.direct_command(s, -obs["proprio"][:, 5])
            s["velocity_cmd"] = obs["command"]

        current = torch.cat((data.qpos[:, :3], data.xmat[:, task.base].flatten(1)), -1)
        if reset:
            self.poses[ids] = current[ids, None]
        else:
            self.poses = torch.cat((current[:, None], self.poses[:, :-1]), 1)
        if len(ids):
            # Trace only due lanes. Bound raw buffers even on a simultaneous
            # reset of 1024+ worlds. Held frames remain immutable for replay.
            self.image = self.image.clone()
            for ix in ids.split(64 if self.enhanced else len(ids)):
                delay = self.visual.latency(ix) if self.visual else 0
                pose = self.poses[ix, delay]
                rotation = pose[:, 3:].view(-1, 3, 3)
                origin = pose[:, :3] + (rotation @ self.mount[ix, :, None]).squeeze(-1)
                z, normals, rho = lab_rays.render(origin, rotation @ self.optical[ix],
                                                  s["layout"], s["stones"], ix, self.challenge,
                                                  full=self.enhanced)
                if self.visual:
                    image = self.visual.capture(z, ix, normals=normals, reflectance=rho,
                                                speed=data.qvel[ix, :2].norm(dim=-1))
                else:
                    image = lab_tof.reduce_depth(z, enhanced=self.enhanced)
                self.image.index_copy_(0, ix, image)
        obs["depth"] = self.image
        return obs

    def step_torch(self, action, tracker):
        bad_action = ~torch.isfinite(action).all(-1)
        action = torch.where(bad_action[:, None], 0., action)
        task = self.task
        ctrl, phase, speed, stance, lift = task.targets(self.state, action)
        before = self.physics.qpos[:, :2].clone()
        with _device(self.device):
            data, contact, pit, bad, overflow = self.physics.advance(ctrl, self.state, self.params)
        self.state, metrics, progress = task.finish(data, self.state, action, phase, speed, stance,
                                                    lift, contact, pit, before)
        self.vision_steps += 1
        self.ticks += 1
        arrived = self.ticks % _CAMERA_STEPS == 0
        obs = self._observe(data, self.tensor(np.flatnonzero(arrived)))
        bad |= ~torch.isfinite(metrics["reward"]) | ~torch.isfinite(progress)
        for key in ("proprio", "command", "height", "velocity", "pose", "depth"):
            bad |= ~torch.isfinite(obs[key].flatten(1)).all(1)
        for key, value in metrics.items():
            fallback = -8. if key == "reward" else int(key == "done")
            metrics[key] = torch.where(bad, torch.full_like(value, fallback), value)
        metrics["numeric_reset"] = bad
        stats = [metrics["done"], metrics["timeout"], metrics["reward"], self.state["stage"] == 2,
                 progress.masked_fill(bad, 0.), metrics["success"], bad, overflow, bad_action]
        if self.toys:
            stats.extend([metrics["arrived"], metrics["gentle"]])
        done, timeout, rewards, reverse, fraction, wins, codes, full, invalid, *toy = torch.stack(stats).cpu().numpy()
        if invalid.any():
            raise FloatingPointError("Non-finite policy action before Isaac Lab step")
        if full.any():
            raise RuntimeError("Newton MJWarp buffer overflow. Aborting this rollout.")
        if codes.any():
            self.faults += int(codes.sum())
            event = dict(iteration=self.iteration, tick=self.tick, envs=np.flatnonzero(codes).tolist())
            print("Newton numeric fault", json.dumps(event), file=sys.stderr)
            if self.fault_log:
                with self.fault_log.open("a") as log:
                    print(json.dumps(event), file=log)
            if self.faults > max(2, self.count // 100):
                raise FloatingPointError("Too many Newton numeric faults in one rollout")
            ids = self.tensor(np.flatnonzero(codes))
            obs = {k: v.index_fill(0, ids, 0) for k, v in obs.items()}
        done = done.astype(bool)
        tracker.step_arrays(rewards, done, reverse.astype(bool), fraction, wins.astype(bool),
                            *(v.astype(bool) for v in toy))
        return obs, metrics, done, timeout.astype(bool), np.flatnonzero(arrived | done)

    def close(self):
        self.physics = self.state = self.visual = self.params = None
