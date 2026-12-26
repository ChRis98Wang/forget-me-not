"""Batched, training-only biped rewards. No foot placement commands or hit tests."""
import torch
from q1_core.contract import DT
from .sensing import local


class Objective:
    def __init__(self, b, z):
        self.b = b
        self.track = torch.zeros(len(z), 5, device=z.device)
        self.count = torch.zeros_like(self.track)
        self.prev_rate = z.new_zeros(len(z), 22)
        self.anchor = z.new_zeros(len(z), 2, 2)
        self.contact = self.anchor[..., 0].bool()
        self.air = self.anchor[..., 0].long()
        self.load = self.anchor[..., 0].clone()
        self.cycles = self.air.clone()
        self.settled = z.bool()
        self.reset_rows = [self.track, self.count, self.prev_rate, self.contact, self.air, self.load, self.cycles, self.settled]
        for key in ("hold", "mid", "away", "summit", "collision", "pressure", "cool", "gate", "wp", "contact_count", "last_side"):
            setattr(self, key, z.long())
            self.reset_rows.append(getattr(self, key))
        for key in ("turned", "climbed", "paused", "on_slope"):
            setattr(self, key, z.bool())
            self.reset_rows.append(getattr(self, key))
        for key in ("slip_sum", "gain"):
            setattr(self, key, z.clone())
            self.reset_rows.append(getattr(self, key))
        names = b.contact.sensor_names
        self.braces = [i for i, k in enumerate(names) if k.endswith(("knee_link", "wrist_yaw_link"))]
        self.brace_links = b.robot.find_bodies([names[i] for i in self.braces], preserve_order=True)[0]
        self.others = [i for i in range(len(names)) if i not in b.soles and
                     not (b.spec.climbing and i in self.braces)]
        self.trunk = b.robot.find_bodies(["pelvis", "torso_link", "left_shoulder_pitch_link",
                                       "right_shoulder_pitch_link"], preserve_order=True)[0]

    def reset(self, ids):
        for value in self.reset_rows:
            value[ids] = 0
        self.last_side[ids] = -1
        self.contact[ids] = True

    def gait(self, vel, ang, up, foot, contact, load, slip, clear):
        b = self.b
        cmd, gait = b.old_command, b.old_gait
        phase = (torch.atan2(gait[:, 0], gait[:, 1])[:, None] / (2 * torch.pi) + cmd.new_tensor([0., .5])) % 1.
        duty = gait[:, 2:3]
        want = phase < duty
        target = want.float() / want.sum(-1, keepdim=True).clamp_min(1)
        weights = load / load.sum(-1, keepdim=True).clamp_min(1)
        transfer = torch.minimum(weights, target).sum(-1)
        match = (want == contact).float().mean(-1)
        peak = (((phase - duty) / (1 - duty).clamp_min(.001)).clamp(0, 1) * torch.pi).sin()
        height = clear[:, :, :4].amin(-1)
        scuff = ((.04 * peak - clear[:, :, 2:].amin(-1)) / .04).clamp(0, 1)
        swing = ((( -((height - .053 * peak) / .032).square()).exp() - scuff) * (peak > .15)).sum(-1)
        touchdown = contact & ~self.contact
        valid = touchdown & (self.air >= 5)
        self.cycles += valid.long()
        # A partially supported step costs a little. There is no target point
        # and no area threshold in the completion condition.
        edge_cost = ((1. - b.coverage) * valid).sum(-1)
        self.air.copy_((self.air + 1) * (~contact & contact.flip(-1)).long())
        self.contact.copy_(contact)
        self.slip_sum += slip.sum(-1)
        self.contact_count += contact.sum(-1)
        speed = cmd[:, :2].norm(dim=1)
        stride = local(foot[..., :2] - self.anchor, b.previous[:, 2, None])
        projected = (stride * cmd[:, None, :2]).sum(-1) / speed[:, None].clamp_min(.01)
        expected = (speed / (1.1 + .95 * speed).clamp(1.18, 1.62)).clamp(.10, .37)
        expected = expected[:, None] * torch.where(self.cycles <= 1, .5, 1.)
        turn = (speed < .04) & (cmd[:, 2].abs() > .15)
        good = valid & ((projected > .46 * expected) | turn[:, None])
        side = good.long().argmax(1)
        alternate = torch.where(self.last_side == side, -1., 1.) * good.any(1)
        self.last_side.copy_(torch.where(good.any(1), side, self.last_side))
        shuffle = (touchdown & ~good).float().sum(1)
        stride_score = (torch.exp(-((projected - expected) / .105)**2) * good).sum(-1)
        self.anchor = torch.where(touchdown[..., None], foot[..., :2], self.anchor)
        rate = b.policy["action"] - b.old_action
        jerk = (rate - self.prev_rate).square().mean(-1)
        self.prev_rate.copy_(rate)
        jitter = ((load - self.load).abs().sum(-1) / (b.dynamics.mass * 9.81)).clamp_max(2.)
        self.load.copy_(load)
        standing = duty[:, 0] >= 1
        support = (weights[:, :, None] * b.critic["feet"][:, :, :2]).sum(1)
        balance = torch.exp(-support.square().sum(-1) / .115**2) * contact.any(1)
        upright = torch.exp(-6 * (1 - up) - .065 * ang[:, :2].square().sum(1))
        motion = b.critic["delta"] / DT
        tracking = torch.exp(-(motion[:, :2] - cmd[:, :2]).square().sum(1) / .048 - (motion[:, 2] - cmd[:, 2]).square() / .40)
        width = b.critic["feet"][:, 0, 1] - b.critic["feet"][:, 1, 1]
        double = contact.all(1)
        stability = (2.2 * tracking + .7 * upright + .55 * balance + .85 * (match - .5) + .65 * (transfer - .5) + .65 * swing
                   +.4 * torch.where(standing, double.float(), -(double & ~want.all(1)).float())
                   -2 * (~contact.any(1)).float() - 1.7 * slip.mean(1) - .24 * jitter - .16 * jerk
                   -.2 * ((width - .178) / .095).square().clamp_max(2)
                   -.04 * b.robot.data.joint_vel.torch.square().mean(1) - .35 * vel[:, 2].square())
        return DT * stability + (.08 * stride_score + .05 * alternate - .09 * shuffle - .045 * edge_cost) * (~standing), swing, tracking

    def platform(self, pos, foot, forces, steady, heel, toe):
        """A brace is legal only with an upward reaction near the deck."""
        b = self.b
        a, r, c, d, z = b.bank.tiles[b.lane, 0, :5].unbind(-1)
        def inside(xyz, margin):
            x, y = xyz[..., :2].unbind(-1)
            return ((x > a[:, None] + margin) & (x < r[:, None] - margin) &
                    (y > c[:, None] + margin) & (y < d[:, None] - margin))
        data = b.robot.data
        links = data.body_link_pose_w.torch[..., :3] - b.origin[:, None]
        wrists = links[:, self.brace_links]
        f = forces[:, :, self.braces]
        active = f.norm(dim=-1) > 8
        legal = inside(wrists, -.045) & ((wrists[..., 2] - z[:, None]).abs() < .17)
        illegal = (active & (~legal[:, None] | (f[..., 2] < .9 * f.norm(dim=-1)))).any((1, 2))
        mass = data.body_mass.torch.reshape(len(pos), -1)
        center = data.body_com_pose_w.torch[..., :3] - b.origin[:, None]
        com = (mass[..., None] * center).sum(1) / mass.sum(1, keepdim=True)
        trunk = inside(torch.cat((links[:, self.trunk], com[:, None]), 1), .045).all(1)
        deck = inside(foot, .095) & ((foot[..., 2] - z[:, None]).abs() < .035) & heel & toe
        full = trunk & deck.all(1) & steady & ~active.any((1, 2))
        self.summit.copy_((self.summit + 1) * full.long())
        achieved = (self.summit >= 50) & ~self.climbed
        self.climbed |= achieved
        height = ((pos[:, 2] - .419) / z.clamp_min(.1)).clamp(0., 1.)
        score = .8 * (height - self.gain) + DT * (deck.float().sum(1) * .35 + full.float()) + 2. * achieved
        self.gain.copy_(height)
        exited = ((foot[..., 0] > r[:, None] + .08) & (foot[..., 2].abs() < .04)).all(1)
        return score, illegal, full, exited

    def score(self, pos, yaw, vel, ang, up, foot, contact, load, slip, clear, heel, toe, forces):
        b = self.b
        stable, swing, tracking = self.gait(vel, ang, up, foot, contact, load, slip, clear)
        spec = b.spec
        mode = spec.mode
        xy = pos[:, :2]
        bank, lane, rows = b.bank, b.lane, b.ids
        delta = b.critic["delta"]
        prev = xy - local(delta[:, :2], delta[:, 2] - yaw)
        double = contact.all(1)
        steady = double & (up > .94) & (vel[:, :3].norm(dim=-1) < .12) & (ang.norm(dim=-1) < .45) & (slip.amax(1) < .10)
        avg = self.slip_sum / self.contact_count.clamp_min(1)
        walked = (self.cycles > 0).all(1) & (avg < .22)
        hit = forces[:, :, self.others].norm(dim=-1).amax((1, 2))
        side = forces[:, :, b.soles, :2].norm(dim=-1).amax((1, 2))
        impact = side > 35.
        bump = impact & (self.cool == 0)
        self.collision += bump.long()
        self.cool.copy_(torch.where(impact, 10, (self.cool - 1).clamp_min(0)))
        self.pressure.copy_((self.pressure + 1) * impact.long())
        fell = (up < (.35 if spec.climbing else .62)) | ((pos[:, 2] - foot[..., 2].amin(1)) < (.135 if spec.climbing else .235))
        fell |= (foot[..., 2].amin(1) < -.25) | (hit > 8)
        failed = fell | (self.pressure >= 10) | (self.collision >= 2) | (side > 180) | (xy[:, 1].abs() > 4.3) | (xy[:, 0] < -2.) | (xy[:, 0] > 8.5)
        # Ordered route and corridor crossings concern the pelvis, never a foot.
        last = bank.last[lane]
        route = bank.route[lane]
        gate = bank.gates[lane, self.gate.clamp_max(bank.gates.shape[1] - 1)]
        x, lo, hi = gate.unbind(1)
        crossed = (prev[:, 0] < x) & (xy[:, 0] >= x) & (xy[:, 1] > lo) & (xy[:, 1] < hi) & (self.gate < bank.count[lane])
        self.gate += crossed.long()
        goal = route[rows, self.wp]
        if mode == "round_trip":
            goal = goal.masked_fill(self.turned[:, None], 0.)
        dist = (goal - xy).norm(dim=1)
        # Project onto the active path segment. Only the base follows a route.
        source = route[rows, (self.wp - 1).clamp_min(0)].masked_fill((self.wp == 0)[:, None], 0.)
        if mode == "round_trip":
            source = torch.where(self.turned[:, None], route[:, 0], source)
        segment = goal - source
        along = ((xy - source) * segment).sum(-1) / segment.square().sum(-1).clamp_min(1.e-6)
        deviation = (xy - source - along.clamp(0, 1)[:, None] * segment).norm(dim=-1)
        if mode == "velocity":
            failed |= xy.norm(dim=-1) > 3.
        else:
            failed |= (deviation > .85) | (b.stand & (xy.norm(dim=-1) > .55))
        if spec.classic:
            failed |= xy[:, 1].abs() > .65
        advance = (goal - prev).norm(dim=1) - dist
        nav = 4. * advance + DT * (.25 * tracking - .12 * dist.clamp_max(2) - .65 * (deviation - .18).clamp_min(0)) + .20 * crossed
        reached = dist < (.12 if spec.classic else .20)
        through = (self.gate == bank.count[lane])
        advance_wp = (dist < .33) & (self.wp < last)
        deck = ((foot[..., 2] - bank.end[lane, None]).abs() < .06).all(1)
        condition = reached & steady & deck & (self.wp == last)
        qualified = through & walked
        if spec.scene in ("ramp", "cross_slope", "rough", "mixed"):
            # Require an actual loaded foot on the rising surface, not just a
            # base crossing above the lane. Ignore gaps and furniture tops.
            z = bank.height(lane, foot[..., :2])
            field_start = bank.gates[lane, (bank.count[lane] - 3).clamp_min(0), 0] - .23
            self.on_slope |= ((load > 5) & (z > .001) & (foot[..., 0] > field_start[:, None])
                            & ((foot[..., 2] - z).abs() < .035)).any(1)
            qualified &= self.on_slope
        if spec.scene in ("stairs_up", "stairs_down", "low_steps", "ramp", "cross_slope"):
            nav -= DT * .35 * ((b.critic["critic"][:, 3] - .419).abs() / .10).clamp_max(1.)
        if spec.scene in ("threshold", "hurdles", "stones", "gaps", "rough", "rubble"):
            nav += DT * .30 * swing
        if mode == "velocity":
            stage = b.old_stage
            cmd = b.old_command
            weight = cmd.new_tensor([1., 1., .3])
            demand = (cmd * weight).norm(dim=-1).clamp_min(.12)
            quality = (1. - ((delta / DT - cmd) * weight).norm(dim=-1) / demand).clamp(0, 1)
            mask = (stage[:, None] == torch.arange(1, 6, device=stage.device)).float()
            self.track += mask * quality[:, None]
            self.count += mask
            scores = self.track / self.count.clamp_min(1)
            condition = (stage == 6) & steady
            qualified = walked & (scores.mean(1) >= .55) & (scores.amin(1) >= .30)
            nav = DT * (1.2 * quality + .3 * tracking)
        elif mode == "start_stop":
            self.mid.copy_((self.mid + 1) * (b.old_pause & reached & steady).long())
            self.paused |= self.mid >= 25
            advance_wp &= self.paused
            qualified &= self.paused
            nav += DT * (steady & b.old_pause) + 1. * (self.mid == 25)
        elif mode == "round_trip":
            self.away.copy_((self.away + 1) * (reached & steady & ~self.turned).long())
            self.turned |= self.away >= 10
            condition &= self.turned & b.guide.returning & (xy.norm(dim=1) < .13)
            nav += 1.5 * (self.away == 10)
        elif spec.climbing:
            bonus, illegal, full, exited = self.platform(pos, foot, forces, steady, heel, toe)
            nav += bonus
            qualified = torch.ones_like(through)
            failed |= illegal
            advance_wp &= self.climbed
            condition = (full if mode == "climb" else self.climbed & exited & reached & steady & (self.wp == last))
        self.wp += advance_wp.long()
        condition = torch.where(b.stand, steady & (xy.norm(dim=1) < .16), condition)
        nav = torch.where(b.stand, DT * steady.float(), nav)
        self.hold.copy_((self.hold + 1) * condition.long())
        self.settled.copy_((self.hold >= torch.where(b.stand, 150, 50)) & ~failed)
        success = self.settled & (qualified | b.stand)
        incomplete = self.settled & ~success
        failed |= incomplete
        b.failed.copy_(failed)
        b.success.copy_(success)
        nav += 5. * success - 3. * failed - .5 * bump + DT * condition
        b.env.extras["reward_channels"] = torch.stack((stable, nav), 1)
        b.env.extras["metrics"] = dict(success=success, fell=fell, level=b.level.clone(),
            collisions=self.collision.clone(), slip=slip.mean(1), double_support=double,
            heel=heel, toe=toe, contact=contact, cycles=self.cycles.clone(), swing=swing,
            coverage=b.coverage, load=load, tracking=tracking, settled=self.settled.clone(), incomplete=incomplete, progress=advance, hold=self.hold.clone(), summit=self.climbed.clone())
