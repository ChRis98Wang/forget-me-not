"""Vector state owned by the route command. No per-world Python simulation."""
import torch

from q1_core.course import sole_quadrature
from q1_core.contract import SOLE_POINTS, SOLE_CENTER, JOINTS, ACTION_SCALE, NOMINAL, CLIMB_LOW, CLIMB_HIGH
from q1_core.prepare import FOOT_BODIES, FOOT_SPHERE_POSITIONS
from q1_core.registry import task_spec
from .family import FAMILY
from .mdp import CRITIC_SHAPES
from .sensing import Guide, Sensors, rotate, local
from .terrain import Bank, lanes


def grid(nx, ny, spacing, origin, device):
    return torch.stack(torch.meshgrid(torch.arange(nx, device=device) * spacing + origin[0],
                                      torch.arange(ny, device=device) * spacing + origin[1], indexing="ij"), -1)


class Batch:
    def __init__(self, env):
        from .dynamics import Dynamics
        from .objective import Objective
        self.env = env
        c = env.cfg
        self.spec = task_spec(FAMILY, c.task_id)
        self.robot = robot = env.scene["robot"]
        if tuple(robot.joint_names) != JOINTS:
            raise RuntimeError("Q1 articulation joint ordering mismatch")
        self.contact = env.scene["contact"]
        self.dynamics = Dynamics(env)
        self.sensors = Sensors(env)
        self.policy = self.sensors.policy
        self.guide = Guide(env, self.spec, self.policy)
        self.ids = torch.arange(env.num_envs, device=env.device)
        self.rng = torch.Generator(device=env.device).manual_seed(c.seed + 1013 * c.split + 77)
        self.bank = Bank(lanes(self.spec, c.layout_seed, c.level, c.variants, c.split), env.device)
        z = self.policy["age"][:, 0].clone()
        self.critic = {k:z.new_zeros((len(z), *shape)) for k, shape in CRITIC_SHAPES.items()}
        self.origin = z.new_zeros(len(z), 3)
        self.lane = z.long()
        self.level = z.long()
        self.current = z.new_tensor(max(c.level, 0), dtype=torch.long)
        self.window = z.new_zeros(20 if FAMILY == "fmn" else 32, 2)
        self.completed = 0
        self.tick = z.long()
        self.stand = z.bool()
        self.success = z.bool()
        self.failed = z.bool()
        self.pending = None
        self.advance = False
        self.ended = False
        self.home = z.new_tensor(NOMINAL)
        self.scale = z.new_tensor(ACTION_SCALE)
        self.low = z.new_tensor(CLIMB_LOW)
        self.high = z.new_tensor(CLIMB_HIGH)
        self.limits = robot.data.joint_pos_limits.torch
        self.feet = robot.find_bodies(list(FOOT_BODIES), preserve_order=True)[0]
        self.soles = self.contact.find_sensors(list(FOOT_BODIES), preserve_order=True)[0]
        if len(self.feet) != 2 or len(self.soles) != 2:
            raise ValueError("expected both ankle contact sensors")
        self.spheres = z.new_tensor([[float(p) for p in row.split()] for row in FOOT_SPHERE_POSITIONS])
        xy, areas = sole_quadrature(SOLE_POINTS)
        self.samples = z.new_full((len(xy), 3), float(SOLE_CENTER[2]))
        self.samples[:, :2] = z.new_tensor(xy)
        self.areas = z.new_tensor(areas / areas.sum())
        self.previous = z.new_zeros(len(z), 3)
        self.objective = Objective(self, z)
        self.local_grid = grid(40, 30, .05, (-.375, -.725), env.device)
        self.wide_grid = grid(32, 32, .20, (-3.1, -3.1), env.device)
        self.fmn_grid = grid(9, 5, .225, (-.9, 0.), env.device).transpose(0, 1).reshape(-1, 2)
        self.fmn_grid[:, 1] = self.fmn_grid[:, 1] * (.2 / .225) - .4

    def indices(self, ids):
        return self.ids[ids] if isinstance(ids, slice) else ids.long()

    def curriculum(self, ids):
        if not self.ended:
            return self.current.float()
        self.ended = False
        ids = self.indices(ids)
        ids = ids[(~self.stand[ids]) & (self.level[ids] == self.current)]
        if self.env.cfg.level < 0 and len(ids):
            rows = torch.stack([self.objective.settled[ids], self.success[ids]], -1).float()
            self.window = torch.cat((self.window, rows))[-len(self.window):]
            self.completed += len(ids)
            if self.completed >= len(self.window):
                settled, passed = self.window.mean(0)
                up = (passed >= .75) if FAMILY == "fmn" else (settled >= .75) & (passed >= .65)
                down = (passed <= .25) if FAMILY == "fmn" else (passed < .20)
                self.current = (self.current + up.long() - down.long()).clamp(0, self.spec.max_level)
                self.completed = 0
        return self.current.float()

    def reset(self, ids):
        ids = self.indices(ids)
        cfg = self.env.cfg
        self.level[ids] = self.current
        variant = torch.randint(cfg.variants, (len(ids),), device=self.ids.device, generator=self.rng)
        self.lane[ids] = variant + (self.current * cfg.variants if cfg.level < 0 else 0)
        self.origin[ids] = self.env.scene.env_origins[ids]
        self.origin[ids, 1] += self.bank.offset[self.lane[ids]]
        robot = self.robot
        d = robot.data
        self.dynamics.reset(ids)
        pose = d.default_root_pose.torch[ids].clone()
        pose[:, :3] += self.origin[ids]
        pose[:, 2] += self.bank.spawn[self.lane[ids]]
        robot.write_root_pose_to_sim_index(root_pose=pose, env_ids=ids)
        robot.write_root_velocity_to_sim_index(root_velocity=d.default_root_vel.torch[ids], env_ids=ids)
        robot.write_joint_position_to_sim_index(position=d.default_joint_pos.torch[ids], env_ids=ids)
        robot.write_joint_velocity_to_sim_index(velocity=d.default_joint_vel.torch[ids], env_ids=ids)
        self.sensors.reset(ids, self.rng)
        self.objective.reset(ids)
        self.tick[ids] = 0
        self.failed[ids] = self.success[ids] = False
        self.previous[ids] = 0.
        self.pending = ids

    def new_commands(self, ids):
        ids = self.indices(ids)
        dice = torch.rand((len(ids), 5), device=ids.device, generator=self.rng)
        self.stand[ids] = (self.env.cfg.split == 0) & (self.spec.classic or self.spec.id == "flat") & (
            self.level[ids] == 0) & (dice[:, 4] < .1)
        self.guide.reset(ids, dice, self.stand[ids])

    def begin(self, action):
        self.dynamics.push(self.tick)
        self.advance = True
        self.ended = False
        self.old_command = self.policy["command"].clone()
        self.old_gait = self.policy["gait"].clone()
        self.old_action = self.policy["action"].clone()
        self.old_stage = self.guide.stage.clone()
        self.old_pause = self.guide.pause.clone()
        self.policy["action"].copy_(action)
        scale = self.scale
        if self.spec.climbing:
            span = torch.where(action >= 0, self.high - self.home, self.home - self.low)
            scale = torch.lerp(torch.minimum(scale, span), span, action.abs())
        target = self.home + scale * action
        if not self.spec.climbing:
            target[:, [3, 9]] = target[:, [3, 9]].clamp_min(.10)
        return target.clamp(self.limits[..., 0], self.limits[..., 1])

    def snapshot(self):
        # During manager construction observations are queried for their shape.
        # Later, each real transition or reset updates only its own rows once.
        stepping = self.advance
        if not stepping and self.pending is None:
            return
        ids = self.ids if stepping else self.pending
        self.advance = False
        self.pending = None
        if stepping:
            self.tick += 1
        d = self.robot.data
        root = d.root_link_pose_w.torch[ids]
        pos, quat = root[:, :3] - self.origin[ids], root[:, 3:]
        x, y, z, w = quat.unbind(-1)
        yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        inv = torch.cat((-quat[:, :3], quat[:, 3:]), -1)
        g = torch.zeros_like(pos)
        g[:, 2] = -1.
        gravity = rotate(inv, g)
        vel = d.root_link_vel_w.torch[ids]
        ang = rotate(inv, vel[:, 3:])
        imu = torch.cat((ang, gravity), -1)
        tick = self.tick[ids]
        self.sensors.proprio(ids, tick, imu, d.joint_pos.torch[ids], d.joint_vel.torch[ids])
        lane = self.lane[ids]
        blind = self.guide.update(ids, tick, self.bank.route[lane], self.bank.last[lane], self.level[ids])
        self.sensors.depth(ids, tick, blind)
        old = self.previous[ids]
        diff = yaw - old[:, 2]
        delta = torch.cat((local(pos[:, :2] - old[:, :2], old[:, 2]), torch.atan2(diff.sin(), diff.cos())[:, None]), 1)
        self.critic["delta"][ids] = delta if stepping else 0.
        self.previous[ids] = torch.cat((pos[:, :2], yaw[:, None]), 1)
        # All downstream tensors are privileged. Nothing below feeds navigation.
        body = d.body_link_pose_w.torch[ids]
        ankle = body[:, self.feet]
        foot_q = ankle[..., 3:]
        center = rotate(foot_q, pos.new_tensor([.0225, 0., -.0411]).expand_as(ankle[..., :3]))
        foot = ankle[..., :3] + center - self.origin[ids, None]
        sole = ankle[:, :, None, :3] - self.origin[ids, None, None] + rotate(
            foot_q[:, :, None, :].expand(-1, -1, 5, -1), self.spheres.expand(len(ids), 2, 5, 3))
        clear = sole[..., 2] - .002 - self.bank.height(lane, sole[..., :2]).clamp_min(-.05)
        forces = self.contact.data.net_normal_forces_w_history.torch[ids]
        if not stepping:
            forces = torch.zeros_like(forces)
        load = forces[:, :, self.soles, 2].mean(1).clamp_min(0)
        contact = load > 3.
        foot_vel = d.body_link_vel_w.torch[ids][:, self.feet]
        v = foot_vel[..., :3] + torch.linalg.cross(foot_vel[..., 3:], center)
        slip = v[..., :2].norm(dim=-1) * contact
        heel = contact & (clear[:, :, :2].amin(-1) < .006)
        toe = contact & (clear[:, :, 2:].amin(-1) < .006)
        toe_clear = clear[:, :, 2:].amin(-1)
        touchdown = contact & ~self.objective.contact[ids]
        if stepping:
            # Diagnostic area, evaluated at the end of the 20 ms control interval.
            # Compare a pitched sole to its own local surface, including on ramps.
            samples = ankle[:, :, None, :3] - self.origin[ids, None, None] + rotate(
                foot_q[:, :, None, :].expand(-1, -1, len(self.samples), -1),
                self.samples.expand(len(ids), 2, -1, 3))
            surface = self.bank.height(lane, samples[..., :2])
            covered = ((surface > -.30) & ((surface - samples[..., 2]).abs() <= .008))
            self.coverage = (covered * self.areas).sum(-1) * contact
        relative = foot - pos[:, None]
        relative[..., :2] = local(relative[..., :2], yaw[:, None])
        x, y, z, w = foot_q.unbind(-1)
        foot_yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) - yaw[:, None]
        ground = self.bank.height(lane, pos[:, :2])
        self.critic["feet"][ids] = torch.cat((relative, torch.stack((
            contact, heel, toe, slip, touchdown, torch.atan2(foot_yaw.sin(), foot_yaw.cos())), -1)), 2)
        self.critic["critic"][ids] = torch.cat((rotate(inv, vel[:, :3]), (pos[:, 2] - ground)[:, None], contact,
            toe_clear, slip, self.dynamics.mass[ids, None], self.dynamics.friction[ids, None]), 1)
        self.critic["remaining"][ids, 0] = 1 - tick.float() / self.env.max_episode_length
        self.labels(ids, pos, yaw, foot, contact)
        if stepping:
            self.objective.score(pos, yaw, vel, ang, -gravity[:, 2], foot, contact, load, slip, clear, heel, toe, forces)
            self.ended = True
        else:
            self.objective.anchor[ids] = foot[..., :2]

    def labels(self, ids, pos, yaw, foot, contact):
        def surface(grid):
            shape = grid.shape[:-1]
            xy = local(grid.reshape(1, -1, 2), -yaw[:, None]) + pos[:, None, :2]
            return self.bank.height(self.lane[ids], xy).reshape(len(ids), *shape)
        if FAMILY == "fmn":
            self.critic["fmn"][ids] = (surface(self.fmn_grid) - pos[:, 2:3]).clamp(-1.2, .5)
            return
        height = surface(self.local_grid)
        self.critic["terrain"][ids, 0] = height - pos[:, 2, None, None] + .36
        self.critic["wide"][ids, 0] = surface(self.wide_grid) - pos[:, 2, None, None] + .36
        feet_z = foot[..., 2]
        support = torch.where(contact.any(1), (feet_z * contact).sum(1) / contact.sum(1).clamp_min(1),
                            feet_z.amin(1))[:, None, None]
        edge = torch.nn.functional.pad(height, (1, 1, 1, 1), mode="replicate")
        contrast = torch.stack([(height - side).abs() for side in (
            edge[:, :-2, 1:-1], edge[:, 2:, 1:-1], edge[:, 1:-1, :-2], edge[:, 1:-1, 2:])]).amax(0)
        risk = torch.maximum((contrast - .02) / .09, torch.maximum((height - support - .12) / .20, (support - height - .14) / .20))
        self.critic["hazard"][ids] = risk[:, :27, 5:25].clamp(0., 1.)
