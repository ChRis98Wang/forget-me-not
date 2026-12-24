"""Isaac Lab 3.1 vector environment for the original T1 recurrent PPO stream."""
from contextlib import contextmanager

import numpy as np
import torch
import warp as wp

from . import challenges, depth, domain, gait, lab_rays, lab_task, lab_tof, route, stair_speed, waypoint
from .env import _BASE_TURN, _CAMERA_STEPS, _layout, _scene
from .lab_physics import Physics
from . import precision_heights, precision_terrain as terrain, precision_walk as walk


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
    walk = False
    record_toy_touch = False
    depth_age_ticks = None  # opt-in timestamp metadata for V5

    def __init__(self, count, cfg, seed, device, *, lab_tof_mode="v25", graph=True, fused_tof=False):
        wp.init()
        self.device = torch.device(device)
        self.count, self.cfg = count, cfg.copy()
        self.iteration = self.tick = self.faults = 0
        self.fault_log = None
        self.challenge = cfg["terrain"] if cfg["terrain"] in challenges.TASKS else None
        self.toys = self.challenge == "toys"
        self.walk = cfg.get("precision_walk", False)
        if self.walk:
            self.field = terrain.Field(count, device, seed)
            self.clearance = None
        self.enhanced = lab_tof_mode == "enhanced"
        if lab_tof_mode not in ("v25", "enhanced") or cfg.get("camera") != "tof_v25":
            raise ValueError("Isaac Lab T1 requires the fixed tof_v25 camera")
        visual, preset = cfg.get("vision_dr", "off"), cfg.get("dr_preset", "off")
        if visual not in ("v25", "off"):
            raise ValueError("Use --vision-dr v25 or off for Isaac Lab T1")
        self.vision_steps = cfg.get("vision_steps", 0)
        self.visual = (lab_tof.ActiveToF(count, seed, device, self.enhanced, fused=fused_tof)
                       if visual == "v25" else None)
        self.dr = domain.Episodes(count, seed, preset) if preset != "off" else None
        self.params = {} if self.dr else None
        self.rng = [np.random.default_rng(seed+i) for i in range(count)]
        rng = np.random.default_rng(0)
        boxes = (challenges.layout(self.challenge, rng, 1., cfg.get("approach_m", .5))
                 if self.challenge else _layout(rng))
        if self.walk:
            boxes = np.tile([0., 0., .01, .01, -1.], (terrain.SLOTS, 1))
        else:
            self.layouts = np.broadcast_to(boxes, (count, *boxes.shape)).astype(np.float32)
        self.stones = np.zeros(count, bool)
        self.ticks = np.zeros(count, np.int64)
        m = _scene(boxes, self.challenge, rolling=self.dr is not None)
        if self.dr:
            m.dof_frictionloss[domain.DOF] = .01
        self.task = lab_task.Task(m, cfg, device)
        self.home = m.key("home").qpos.astype(np.float32)
        with _device(self.device):
            self.physics = Physics(m, count, self.device, self.challenge, self.dr, graph,
                                   precision_walk=self.walk)
        self.state = {}

        def allocate(dtype, **shapes):
            for k, shape in shapes.items():
                self.state[k] = torch.zeros((count, *shape), dtype=dtype, device=device)

        allocate(torch.float32, phase=(), speed=(), prev=(12,), last_ctrl=(12,))
        allocate(torch.int32, steps=(), waited=(), stage=())
        if self.walk:
            walk.init(self.task, device, seed)
            allocate(torch.float32, layout=(terrain.SLOTS, 5), goal=(2,), goal_yaw=(), twist=(3,),
                     length=(), best=(), remaining=(),
                     cap=(), since_landing=(2,), clean_distance=())
            allocate(torch.bool, initial_blind=(), dirty=(), touched=(2,), rear_active=(2,))
            allocate(torch.int32, toy_object=(terrain.SLOTS,), air=(2,), walk_level=())
            if self.task.walk_reward_v3:
                from .uwb import SimUWB
                self.task.uwb = SimUWB(count, device, seed, randomized=self.dr is not None)
                allocate(torch.float32, prev_soles=(4, 3), adjust_ticks=())
                if self.task.walk_reward_v4:
                    allocate(torch.float32, leg_origin=(2,))
                    allocate(torch.bool, return_leg=(), practice_leg=())
                    self.task.practice_rng = torch.Generator(device=device).manual_seed(seed+0x5711)
                    self.task.return_rng = torch.Generator(device=device).manual_seed(seed+0x5712)
            else:
                allocate(torch.float32, cmd_hist=(3, 3), cmd_bias=(3,))
                allocate(torch.long, cmd_delay=())
        elif self.task.waypoint:
            self.wp_rng = [waypoint.generator(seed+i) for i in range(count)]
            self.paths = np.zeros((count, waypoint.COUNT+1, 2), np.float32)
            allocate(torch.int32, wp_index=())
        if self.task.stair_velocity:
            self.speed_rng = [stair_speed.generator(seed+i) for i in range(count)]
            self.programs = np.zeros((count, 2*stair_speed.BLOCKS, 3), np.float32)
            allocate(torch.int32, stage_tick=())
        if self.toys:
            if self.task.toy_corridor:
                allocate(torch.bool, toy_segment_hit=())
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
        return torch.as_tensor(x, dtype=dtype).to(self.device, non_blocking=True)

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
        starts = np.broadcast_to(self.home, (len(lanes), len(self.home))).copy()
        for row, i in enumerate(lanes):
            if self.challenge and not self.walk:
                self.layouts[i] = challenges.layout(self.challenge, self.rng[i], cfg["difficulty"], task.approach)
            elif self.stones[i]:
                self.layouts[i] = _layout(self.rng[i], cfg["difficulty"], task.approach)
            if task.stable:
                y, yaw = route.spawn(self.rng[i])
                starts[row, 1] = y
                starts[row, 3:7] = (np.cos(yaw/2), 0., 0., np.sin(yaw/2))
            if task.stair_velocity:
                self.programs[i] = stair_speed.sample(self.speed_rng[i], task.speed, task.fixed_speed)
            if task.waypoint and not self.walk:
                turn = task.turn if self.challenge else _BASE_TURN + (task.approach if self.stones[i] else 0.)
                self.paths[i] = waypoint.make_path(cfg["terrain"], turn, self.layouts[i], self.wp_rng[i])
        # Replace rows out of place. Previous commands/residuals may still
        # belong to earlier PPO ticks and must never be changed on reset.
        for k in ("steps", "stage", "waited", "phase", "speed", "prev", "cooldown",
                  "events", "peak", "total", "worst", "toy_segment_hit", "stage_tick"):
            if k in s:
                s[k] = s[k].index_fill(0, ids, 0)
        s["last_ctrl"] = s["last_ctrl"].index_copy(0, ids, task.home.expand(len(ids), -1))
        # Layout and program buffers are internal state, never observations
        # retained by PPO. Only transfer changed lanes after the first reset.
        def update(dst, name, values):
            if name not in dst or len(lanes) == self.count:
                dst[name] = self.tensor(values)
            else:
                dst[name].index_copy_(0, ids, self.tensor(values[lanes]))

        # The periodic field writes its physical slots directly on device.
        if not self.walk:
            update(s, "layout", self.layouts)
        update(s, "stones", self.stones)
        if self.walk:
            level = challenges.toy_level(cfg["difficulty"])
            self.field.reset(ids, level)
            initial = self.tensor(starts, torch.float32)
            walk.reset(task, s, ids, initial, level, self.dr is not None)
            if task.walk_reward_v4:
                from .precision_practice import arrange
                s["return_leg"][ids] = False
                s["practice_leg"][ids] = arrange(self.field, ids, initial, s["goal"][ids],
                                                  level, task.practice_rng)
            self.field.refresh(s, lanes, starts[:, :2], ids, reset=True)
        elif task.waypoint:
            update(s, "path", self.paths)
            s["wp_index"] = s["wp_index"].index_fill(0, ids, 1)
        if task.stair_velocity:
            update(s, "program", self.programs)
        v = self.visual.reset(done, self.vision_steps) if self.visual else None
        pitch = task.pitch + (v["pitch"] if v else 0.)
        r = depth.rotation(np, v["roll"] if v else 0., np.clip(pitch, -90., 90.), v["yaw"] if v else 0.)
        self.optical = self.tensor(r, torch.float32).expand(self.count, 3, 3)
        self.mount = self.tensor(task.mount + v["mount"] if v else task.mount, torch.float32).expand(self.count, 3)
        p = self.dr.reset(done) if self.dr else None
        if p:
            for key in ("delay", "feedback_delay", "sensor_bias", "wrench", "push_tick"):
                update(self.params, key, p[key])
            update(self.params, "key", p["key"].view(np.int32))
            vel = domain.initial({k: p[k][lanes] for k in ("q0", "wheel0")}, starts)
        else:
            vel = np.zeros((len(lanes), 20), np.float32)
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

    def _dynamic_labels(self, obs, ids, partial):
        from .dynamic_footholds import query_geometry
        task, s = self.task, self.state
        # Preserve fresh rows from the same tick on a partial reset. PPO
        # retains references to old observations until the rollout is packed.
        if partial:
            self.geometry = self.geometry.clone()
            self.sweep = self.sweep.clone()
            self.clearance = self.clearance.clone()
        else:
            self.geometry = obs["pose"].new_zeros((self.count, 28))
            self.sweep = obs["pose"].new_zeros((self.count, 14))
            self.clearance = obs["pose"].new_zeros((self.count, 196))
        if len(ids):
            twist = s["walk_cmd"][ids]
            centres, path = query_geometry(obs["proprio"][ids], twist, task.frequency, task.duty)
            self.geometry[ids] = torch.cat((centres.flatten(1), path.flatten(1)), -1)
            gap, sweep = precision_heights.dynamic_clearance(
                task, obs["pose"][ids], self.field.maps, ids, centres, path, twist[:, 2])
            self.clearance[ids] = gap
            self.sweep[ids] = sweep
        obs.update(query_geometry=self.geometry, sweep_clearance=self.sweep)

    def _observe(self, data, ids, reset=False):
        s, task = self.state, self.task
        obs = task.observe(data, s, field=getattr(self, "field", None), reset=reset)
        if self.params is not None:
            obs["proprio"] = self._feedback(obs["proprio"], ids, reset)
        if self.walk:
            s["wp_command"] = obs["command"]
            requested = waypoint.walk_velocity(task.xp, obs["command"], task.speed,
                                               -obs["proprio"][:, 5], forward_cap=s["cap"],
                                               previous=s["speed"])
            s["walk_cmd"] = gait.walk_blend(task.xp, s["twist"], requested)
            # A partial reset replaces only the affected camera frames. Reuse
            # any other fresh labels already computed on this control tick.
            previous = self.clearance if reset and len(ids) < self.count else None
            if task.walk_reward_v7:
                self._dynamic_labels(obs, ids, previous is not None)
            else:
                self.clearance = precision_heights.foot_clearance(
                    task, obs["pose"][:, :3], obs["pose"][:, 3], s["layout"], ids, previous)
            obs["clearance"] = self.clearance
        elif task.waypoint:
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
            depth_only = self.visual is None or not self.enhanced
            for ix in ids.split(lab_rays.render_chunk(depth_only)):
                delay = self.visual.latency(ix) if self.visual else 0
                if self.depth_age_ticks is not None:
                    self.depth_age_ticks[ix] = delay
                pose = self.poses[ix, delay]
                rotation = pose[:, 3:].view(-1, 3, 3)
                origin = pose[:, :3] + (rotation @ self.mount[ix, :, None]).squeeze(-1)
                z, normals, rho = lab_rays.render(origin, rotation @ self.optical[ix],
                                                  self.field.maps.flatten(1, 2) if self.walk else s["layout"],
                                                  s["stones"], ix, self.challenge, depth_only=depth_only,
                                                  precision_walk=self.walk)
                if self.visual:
                    image = self.visual.capture(z, ix, normals=normals, reflectance=rho,
                                                speed=data.qvel[ix, :2].norm(dim=-1))
                else:
                    image = lab_tof.reduce_depth(z)
                self.image.index_copy_(0, ix, image)
        obs["depth"] = self.image
        return obs

    def step_torch(self, action, tracker):
        bad_action = ~torch.isfinite(action).all(-1)
        action = torch.where(bad_action[:, None], 0., action)
        task = self.task
        timer = getattr(self, "phase_timer", None)
        ctrl, phase, speed, stance, lift = task.targets(self.state, action)
        before = self.physics.qpos[:, :2].clone()
        with _device(self.device):
            data, contact, pit, bad, overflow = self.physics.advance(ctrl, self.state, self.params)
        if timer:
            timer.mark("physics")
        if self.walk:
            if task.walk_reward_v7:
                support = torch.cat((contact[:, :2] & (self.state["air"] >= 2), contact[:, 2:]), 1)
                returning = self.state["return_leg"]
            level = challenges.toy_level(tracker.config["difficulty"])
            self.state, metrics, progress = walk.finish(task, data, self.state, action, phase, speed,
                                                        stance, lift, contact, before, level)
            if task.walk_reward_v7:
                metrics.update(query_support=support, query_return=returning,
                               query_actual_xy=data.site_xpos[:, task.sites, :2])
        else:
            self.state, metrics, progress = task.finish(data, self.state, action, phase, speed, stance,
                                                        lift, contact, pit, before)
        if timer:
            timer.mark("task")
        if self.record_toy_touch:
            # These are per-limb peak-force events from the physics substeps.
            # Capture them before reset, never in the observation dictionary.
            metrics["limb_toy_touch"] = self.state["toy_touch"].clone()
        self.vision_steps += 1
        self.ticks += 1
        arrived = self.ticks % _CAMERA_STEPS == 0
        obs = self._observe(data, self.tensor(np.flatnonzero(arrived)))
        if timer:
            timer.mark("observe")
        bad |= ~torch.isfinite(metrics["reward"]) | ~torch.isfinite(progress)
        for key in ("proprio", "command", "height", "velocity", "pose", "depth"):
            bad |= ~torch.isfinite(obs[key].flatten(1)).all(1)
        if self.walk:
            bad |= ~torch.isfinite(obs["clearance"]).all(1)
            if task.walk_reward_v7:
                bad |= ~torch.isfinite(obs["sweep_clearance"]).all(1)
        epa, fatal = self.physics.overflow.masks(overflow)
        stats = [metrics["done"], metrics["timeout"], metrics["reward"], self.state["stage"] == 2,
                 progress, metrics["success"], bad, fatal, bad_action]
        if self.toys:
            stats.extend([metrics["arrived"], metrics["gentle"]])
        if self.walk:
            stats.extend(data.qpos[:, :2].T)
        done, timeout, rewards, reverse, fraction, wins, codes, full, invalid, *toy = torch.stack(stats).cpu().numpy()
        if invalid.any():
            raise FloatingPointError("Non-finite policy action before Isaac Lab step")
        if full.any() or codes.any():
            self.physics.overflow.report(overflow, codes.astype(bool), full.astype(bool),
                                         self.iteration, self.tick, self.fault_log)
            self.faults += int(codes.sum())
            if self.faults > max(2, self.count // 100):
                raise FloatingPointError("Too many Newton numeric faults in one rollout")
            # Healthy steps need no per-metric mask kernels. Patch the same
            # lanes for the host tracker and the device replay on a fault.
            failed = codes.astype(bool)
            ids = self.tensor(np.flatnonzero(failed))
            obs = {k: v.index_fill(0, ids, 0) for k, v in obs.items()}
            for key, value in metrics.items():
                fallback = -8. if key == "reward" else int(key in ("done", "segment_done"))
                metrics[key] = value.index_fill(0, ids, fallback)
            done[failed], rewards[failed] = 1., -8.
            for value in (timeout, reverse, fraction, wins, *toy):
                value[failed] = 0.
        metrics["numeric_reset"], metrics["epa_reset"] = bad, epa
        done = done.astype(bool)
        finished = done
        if self.walk:
            # Segment completion never resets gait, pose history or attention.
            finished = done | toy[0].astype(bool)
            xy = np.column_stack(toy[2:])
            toy = toy[:2]
            moved = np.any(np.floor(xy/terrain.CELL) != self.field.center, axis=1)
            lanes = np.flatnonzero(moved & ~done)
            if len(lanes):
                ids = self.tensor(lanes)
                self.field.refresh(self.state, lanes, xy[lanes], ids)
                with _device(self.device):
                    self.physics.update_layout(ids, self.state)
        if self.walk and tracker.course:
            prior_generation = tracker.generation[finished & ~done]
        tracker.step_arrays(rewards, finished, reverse.astype(bool), fraction, wins.astype(bool),
                            *(v.astype(bool) for v in toy))
        if self.walk and tracker.course:
            # Do not count an old field against a newly promoted level.
            stale = finished & ~done
            tracker.generation[stale] = prior_generation
        return obs, metrics, done, timeout.astype(bool), np.flatnonzero(arrived | done)

    def close(self):
        self.physics = self.state = self.visual = self.params = None
        self.clearance = self.field = None
