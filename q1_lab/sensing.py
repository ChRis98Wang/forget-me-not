"""Onboard causal buffers. Data exposed here never depend on a world transform."""
import math
import torch

from q1_core.contract import Camera, DT, FRAME_STRIDE, ACTOR_SHAPES


def rotate(q, v):
    """Apply an xyzw quaternion to a vector, retaining arbitrary batch axes."""
    u = q[..., :3]
    t = 2 * torch.linalg.cross(u, v)
    return v + q[..., 3:] * t + torch.linalg.cross(u, t)


def local(v, angle):
    x, y = v.unbind(-1)
    c, s = angle.cos(), angle.sin()
    return torch.stack((c * x + s * y, c * y - s * x), -1)


class Sensors:
    def __init__(self, env):
        self.camera = cam = Camera(**env.cfg.calibration)
        self.dr = env.cfg.dr
        self.sensor = env.scene["tof"]
        dev = env.device
        n = env.num_envs
        self.random = torch.Generator(device=dev).manual_seed(env.cfg.seed + 3331)
        self.cal = torch.as_tensor(cam.rays(), device=dev, dtype=torch.float32).norm(dim=-1)
        self.policy = {k:torch.zeros((n, *(shape or self.cal.shape)), device=dev)
                     for k, shape in ACTOR_SHAPES.items()}
        self.history = torch.zeros(n, 3, 50, device=dev)
        self.noise = self.cal.new_tensor([.012] * 3 + [.006] * 3 + [.002] * 22 + [.045] * 22)
        self.delays = torch.zeros(n, 4, device=dev, dtype=torch.long)
        self.pending = torch.zeros_like(self.policy["depth"])
        self.capture = torch.full((n,), -1, device=dev, dtype=torch.long)
        self.exposed = self.capture.clone()

    def reset(self, ids, rng):
        if self.dr:
            self.delays[ids] = torch.randint(3, (len(ids), 4), device=self.cal.device, generator=rng)
        self.capture[ids] = -1
        self.exposed[ids] = -1
        self.pending[ids] = 0
        self.history[ids] = 0
        for value in self.policy.values():
            value[ids] = 0

    def proprio(self, ids, tick, imu, q, dq):
        current = torch.cat((imu, q, dq), -1)
        if self.dr:
            current = current + torch.randn(current.shape, device=q.device, generator=self.random) * self.noise
            current[:, 3:6] = torch.nn.functional.normalize(current[:, 3:6], dim=1)
        # First sample is held through startup. Independent IMU and encoder taps.
        self.history[ids, tick % 3] = current
        for i, (name, part) in enumerate((("imu", slice(6)), ("q", slice(6, 28)), ("dq", slice(28, 50)))):
            tap = (tick - self.delays[ids, i]).clamp_min(0) % 3
            self.policy[name][ids] = self.history[ids, tap, part]

    def depth(self, ids, tick, blind):
        # The sensor itself owns its 100 ms schedule and BVH. Distances are
        # radial. A ray is [x,y,1] in optical coordinates before normalisation.
        cam = self.camera
        image = self.sensor.data.ray_distances.torch.view(-1, cam.height, cam.width)
        take = ids[(tick % FRAME_STRIDE == 0) & ~blind]
        z = image[take] / self.cal
        good = (z >= cam.near) & (z <= cam.far) & torch.isfinite(z)
        if self.dr:
            z = z + .004 * torch.randn(z.shape, device=z.device, generator=self.random)
            good = good & (z >= cam.near) & (z <= cam.far) & (torch.rand(z.shape, device=z.device, generator=self.random) > .015)
        self.pending[take] = z.masked_fill(~good, 0.)
        self.capture[take] = tick[(tick % FRAME_STRIDE == 0) & ~blind]
        deliver = (self.capture[ids] >= 0) & (tick - self.capture[ids] == self.delays[ids, 3]) & ~blind
        got = ids[deliver]
        self.policy["depth"][got] = self.pending[got]
        self.exposed[got] = self.capture[got]
        hidden = ids[blind]
        self.policy["depth"][hidden] = 0.
        self.capture[hidden] = -1
        self.policy["valid"][ids, 0] = self.policy["depth"][ids].flatten(1).any(-1).float()
        self.policy["age"][ids, 0] = (tick - self.exposed[ids].clamp_min(0)).float() * DT


class Guide:
    """Relative waypoint and velocity instructions from user route + IMU/FK only."""
    def __init__(self, env, spec, policy):
        from .odometry import Odometry
        self.odom = Odometry(env.cfg.model_path, env.num_envs, env.device)
        self.spec = spec
        self.policy = policy
        z = policy["age"][:, 0].clone()
        self.dwell = z.long()
        self.index = z.long()
        self.phase = z.clone()
        self.speed = z.clone()
        self.duty = z.clone()
        self.sign = z.clone()
        self.returning = z.bool()
        self.pause = z.bool()
        self.stage = z.long()

    def reset(self, ids, dice, stand):
        self.odom.reset(ids)
        self.returning[ids] = False
        self.pause[ids] = False
        self.index[ids] = self.dwell[ids] = self.stage[ids] = 0
        self.phase[ids] = (dice[:, 0] > .5).float() * .5
        self.speed[ids] = (.24 + .27 * dice[:, 1]) * (.68 if self.spec.climbing or self.spec.scene.startswith("stairs") else 1)
        self.speed[ids] *= (~stand).float()
        self.duty[ids] = .56 + .08 * dice[:, 2]
        self.sign[ids] = torch.where(dice[:, 3] > .5, 1., -1.)

    def update(self, ids, tick, route, last, level):
        p = self.policy
        xy, yaw = self.odom.step(ids, p["imu"][ids], p["q"][ids])
        idx = self.index[ids]
        rows = torch.arange(len(ids), device=idx.device)
        rel = local(route[rows, idx] - xy, yaw)
        dist = rel.norm(dim=-1)
        mode = self.spec.mode
        stand = self.speed[ids] == 0.
        self.pause[ids] = False
        if mode == "velocity":
            stage = (tick[:, None] >= tick.new_tensor([25, 110, 195, 275, 350, 435])).sum(-1)
            self.stage[ids] = stage
            v = .23 + .045 * level
            side = self.sign[ids] * (.13 + .03 * level)
            turn = -self.sign[ids] * (.48 + .15 * level)
            cmd = torch.stack((v * ((stage == 1).float() - .74 * (stage == 3) + .73 * (stage == 5)),
                             side * ((stage == 2).float() - .65 * (stage == 5)),
                             turn * ((stage == 4).float() - .4 * (stage == 5))), -1)
            rel = .8 * cmd[:, :2]
        else:
            holding = ((mode == "start_stop") & (idx == 0)) | ((mode == "traverse") & (idx == last - 1))
            near = dist <= torch.where((idx == last) | holding, .10, .17)
            dwell = (self.dwell[ids] + 1) * near.long()
            self.dwell[ids] = dwell
            if mode == "round_trip":
                self.returning[ids] |= (dwell >= 10) & ~stand
            wait = holding & (dwell <= (65 if mode == "start_stop" else 95))
            self.pause[ids] = near & wait
            advance = near & (idx < last) & ~wait
            self.index[ids] += advance.long()
            self.dwell[ids[advance]] = 0
            goal = route[rows, self.index[ids]].masked_fill(self.returning[ids, None], 0.)
            rel = local(goal - xy, yaw)
            dist = rel.norm(dim=-1)
            velocity = rel * (torch.minimum(self.speed[ids], 1.45 * dist) / dist.clamp_min(.001))[:, None]
            velocity[:, 1].clamp_(-.20, .20)
            turn = (-1.6 * yaw if self.spec.classic else
                  1.45 * torch.atan2(rel[:, 1], rel[:, 0]) * (dist > .2))
            cmd = torch.cat((velocity, turn.clamp(-.75, .75)[:, None]), -1)
            ready = (mode == "start_stop") & (tick < 25)
            cmd[(dist <= .10) | self.pause[ids] | ready] = 0
        cmd[stand] = 0
        rel[stand] = 0
        p["command"][ids] = cmd
        p["goal"][ids] = rel
        moving = cmd.norm(dim=1) > 1.e-5
        a = self.phase[ids] * 2 * math.pi
        gait = torch.stack((a.sin(), a.cos(), self.duty[ids]), -1)
        gait[~moving] = gait.new_tensor([0., 1., 1.])
        p["gait"][ids] = gait
        hz = (1.10 + .95 * cmd[:, :2].norm(dim=1)).clamp(1.18, 1.62)
        self.phase[ids] = (self.phase[ids] + DT * hz * moving) % 1
        return self.returning[ids]
