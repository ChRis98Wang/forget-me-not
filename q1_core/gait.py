"""Biped support, contact-point slip and event-based gait shaping for Q1."""
import mujoco as mj
import numpy as np

from .contract import DT, SOLE_CENTER, gait_frequency
from .navigation import heading
from .prepare import FOOT_BODIES, FOOT_SPHERE_RADIUS


class FootSensors:
    """Count load-bearing terrain contacts, aggregating all physics substeps."""

    def __init__(self, model, climbing=False):
        self.model = model
        self.platform = mj.mj_name2id(model, mj.mjtObj.mjOBJ_GEOM, "platform")
        self.barriers = {i for i in range(model.ngeom)
                         if (model.geom(i).name or "").startswith("barrier_")}
        self.braces = set()
        if climbing:
            if self.platform < 0:
                raise ValueError("climbing requires an independent platform")
            # The verified V3 has wrist boxes and knee-link cylinders. There are
            # no fingers, hooks or adhesion. Only top-facing contacts can brace.
            for side in ("left", "right"):
                for suffix in ("wrist_yaw_link", "knee_link"):
                    body = model.body(f"{side}_{suffix}")
                    if not body.geomnum[0]:
                        raise ValueError(f"{body.name} has no contact primitive")
                    self.braces.add(body.id)
        self.ids = [model.body(name).id for name in FOOT_BODIES]
        self.geoms = np.array([[model.geom(f"{name}_foot_{j}").id for j in range(5)]
                               for name in FOOT_BODIES])
        self.index = {int(geom): (i, j) for i, row in enumerate(self.geoms)
                      for j, geom in enumerate(row)}
        self.jac = np.zeros((3, model.nv))
        self.wrench = np.zeros(6)
        self.clear()

    def clear(self):
        self.load = np.zeros((2, 5))
        self.weighted_speed = np.zeros(2)
        self.landing_world = np.zeros((2, 3))
        self.landing_rotation = np.zeros((2, 3, 3))
        self.landing_substep = np.full(2, -1)
        self.landing_surface = np.zeros(2)
        self.samples = 0
        self.body_hit = False
        self.obstacle_force = 0.
        self.slope_load = 0.
        self.platform_load = np.zeros(2)
        self.assist_force = 0.

    def record(self, data, velocity):
        self.samples += 1
        substep_load = np.zeros(2)
        for k, contact in enumerate(data.contact):
            a, b = contact.geom
            if self.model.geom_bodyid[b] == 0:
                a, b = b, a
            if self.model.geom_bodyid[a] != 0 or contact.efc_address < 0:
                continue
            mj.mj_contactForce(self.model, data, k, self.wrench)
            normal_force = max(0., self.wrench[0])
            # Contact normal points from geom1 to geom2. Reorient it from the
            # world surface to the robot, including for reversed geom order.
            vertical = contact.frame[2] * (1. if contact.geom[0] == a else -1.)
            if b not in self.index:
                if (a == self.platform and vertical >= .90
                        and self.model.geom_bodyid[b] in self.braces):
                    self.assist_force = max(self.assist_force, normal_force * vertical)
                elif a in self.barriers and not self.braces:
                    self.obstacle_force = max(self.obstacle_force, normal_force)
                else:
                    self.body_hit |= normal_force > 8.
                continue
            if a in self.barriers or vertical < .65:
                self.obstacle_force = max(self.obstacle_force, normal_force)
                continue
            foot, point = self.index[b]
            load = normal_force * vertical
            self.load[foot, point] += load
            if self.model.geom_type[a] == mj.mjtGeom.mjGEOM_HFIELD:
                self.slope_load += load
            if a == self.platform:
                self.platform_load[foot] += load
            substep_load[foot] += load
            if substep_load[foot] > 3. and self.landing_substep[foot] < 0:
                # mj_step contact geometry still corresponds to the pre-integration pose.
                body = self.ids[foot]
                rotation = data.xmat[body].reshape(3, 3)
                self.landing_substep[foot] = self.samples - 1
                self.landing_world[foot] = data.xpos[body] + rotation @ SOLE_CENTER
                self.landing_rotation[foot] = rotation
                top = data.geom_xpos[a, 2]
                if self.model.geom_type[a] == mj.mjtGeom.mjGEOM_BOX:
                    top += self.model.geom_size[a, 2]
                if self.model.geom_type[a] == mj.mjtGeom.mjGEOM_HFIELD:
                    top = contact.pos[2]
                self.landing_surface[foot] = top
            mj.mj_jac(self.model, data, self.jac, None, contact.pos, self.ids[foot])
            speed = np.linalg.norm(self.jac[:2] @ velocity)
            self.weighted_speed[foot] += load * speed

    def read(self, data, terrain, pose):
        rot = data.xmat[self.ids].reshape(2, 3, 3)
        feet = data.xpos[self.ids] + rot @ SOLE_CENTER
        sphere = data.geom_xpos[self.geoms]
        surface = terrain.height(sphere[..., 0], sphere[..., 1])
        # Limit rewards from simply hanging a foot over the void.
        floor = np.where(surface > -.40, surface, 0.)
        clearance = sphere[..., 2] - FOOT_SPHERE_RADIUS - floor
        pressure = self.load / max(1, self.samples)
        load = pressure.sum(axis=1)
        contact = load > 3.
        slip = np.where(contact, self.weighted_speed / np.maximum(1e-8, self.load.sum(1)), 0.)
        local = feet - pose[:3]
        local[:, :2] = local[:, :2] @ heading(pose[3])
        yaw = np.arctan2(rot[:, 1, 0], rot[:, 0, 0]) - pose[3]
        return dict(feet=local.astype(np.float32), foot_yaw=np.arctan2(np.sin(yaw), np.cos(yaw)),
                    foot_world=feet, contact=contact,
                    slope_load=self.slope_load/max(1, self.samples),
                    platform_load=self.platform_load.copy() / max(1, self.samples),
                    obstacle_force=float(self.obstacle_force), assist_force=float(self.assist_force),
                    landing_world=self.landing_world.copy(),
                    landing_rotation=self.landing_rotation.copy(),
                    landing_substep=self.landing_substep.copy(),
                    landing_surface=self.landing_surface.copy(),
                    heel=contact & (pressure[:, :2].sum(1) > 1.5),
                    toe=contact & (pressure[:, 2:].sum(1) > 1.5), load=load, slip=slip,
                    clearance=clearance[:, :4].min(1), toe_clearance=clearance[:, 2:].min(1),
                    double_support=bool(contact.all()), body_hit=bool(self.body_hit))


class GaitScore:
    """Heel/forefoot contacts feed rewards and metrics only. All sizes are per leg."""

    def __init__(self, info):
        self.prev = info["contact"].copy()
        self.anchor = info["foot_world"][:, :2].copy()
        self.air = np.zeros(2)
        self.last_side = -1
        self.stepped = np.zeros(2, dtype=bool)
        self.prev_action = np.zeros(22)
        self.prev_rate = np.zeros(22)
        self.prev_load = info["load"].copy()

    def score(self, info, obs, action, data, mass, yaw, torque_ratio):
        cmd, gait = obs["command"], obs["gait"]
        contact, load, slip = info["contact"], info["load"], info["slip"]
        foot = info["foot_world"][:, :2]
        stand = gait[2] >= 1.
        phase = (np.arctan2(gait[0], gait[1]) / (2 * np.pi) + np.array([0., .5])) % 1.
        desired = phase < gait[2]
        support = float(np.mean(contact == desired))
        # A real periodic weight transfer is required even if both feet brush the ground.
        target = desired.astype(float) / max(1, desired.sum())
        transfer = float(np.minimum(load / max(1., load.sum()), target).sum())
        swing = np.clip((phase - gait[2]) / max(.001, 1. - gait[2]), 0., 1.)
        peak = np.sin(np.pi * swing)
        active = peak > .15
        lift = np.exp(-((info["clearance"] - .053 * peak) / .032) ** 2)
        scuff = np.maximum(.040 * peak - info["toe_clearance"], 0.) / .04
        clearance = float(np.sum(active * (lift - np.minimum(1., scuff))))
        if stand:
            clearance = 0.

        # Count short contacts, but don't pay an alternation bonus for chatter.
        touchdown = contact & ~self.prev
        info["touchdown"] = touchdown.copy()
        stride, alternate, shuffle = 0., 0., 0.
        speed = np.linalg.norm(cmd[:2])
        for i in np.flatnonzero(touchdown):
            landing = info["landing_world"][i, :2]
            if not stand:
                # Sideways scissoring or sliding back cannot earn forward stride.
                # Reverse commands deliberately reverse the sign during blind return.
                delta = (landing - self.anchor[i]) @ heading(yaw)
                distance = delta @ cmd[:2] / max(.01, speed)
                expected = np.clip(speed / gait_frequency(cmd), .10, .37)
                if not self.stepped[i]:
                    expected *= .5
                # Turning in place also needs alternating support. A short
                # translational stride is correct during pure yaw commands.
                rotating = speed < .04 and abs(cmd[2]) > .15
                tiny = (not rotating and distance < .46 * expected) or self.air[i] < .10 or touchdown.all()
                shuffle += float(tiny)
                if not tiny:
                    alternate += 1. if i != self.last_side else -1.
                    if not rotating:
                        stride += np.exp(-((distance - expected) / .105) ** 2)
                    self.last_side = i
                    self.stepped[i] = True
            self.anchor[i] = landing
        self.air = np.where(contact, 0., self.air + DT)
        self.prev = contact.copy()

        v = data.qvel[:2] @ heading(yaw)
        track = np.exp(-np.sum((v - cmd[:2]) ** 2) / .048 - (data.qvel[5] - cmd[2]) ** 2 / .40)
        progress = np.clip(v @ cmd[:2] / max(.02, speed * speed), -1., 1.)
        balance_xy = np.average(foot, axis=0, weights=load + 1e-6)
        com_error = np.linalg.norm(data.subtree_com[1, :2] - balance_xy)
        upright = np.exp(-6. * (1. - data.xmat[1, 8]) - .065 * np.sum(data.qvel[3:5] ** 2))
        balance = np.exp(-(com_error / .115) ** 2) * float(contact.any())
        double = float(info["double_support"])
        no_support = float(not contact.any())
        jitter = float(np.minimum(2., np.abs(load - self.prev_load).sum() / (mass * 9.81)))
        self.prev_load = load.copy()
        rate = action - self.prev_action
        jerk = np.mean((rate - self.prev_rate) ** 2)
        self.prev_action, self.prev_rate = action.copy(), rate
        width = info["feet"][0, 1] - info["feet"][1, 1]
        # Neutral V3 ankle separation is approximately 178 mm.
        width_cost = min(2., ((width - .178) / .095) ** 2)
        metrics = dict(step_width_m=width, velocity=track, progress=progress, phase_match=support, weight_transfer=transfer,
                       clearance=clearance, stride=stride, alternation=alternate, shuffle=shuffle,
                       upright=upright, balance=balance, double_support=double, flight=no_support,
                       slip_mps=slip.sum() / max(1, contact.sum()), load_jitter=jitter,
                       action_jerk=jerk, effort=np.mean(torque_ratio ** 2))
        info["metrics"] = {k: float(v) for k, v in metrics.items()}
        # Dense terms integrate over time. A touchdown is an event, counted once.
        dense = (2.2 * track + 1.3 * progress + .7 * upright + .55 * balance
                 + .85 * (support - .5) + .65 * (transfer - .5) + .65 * clearance
                 + .40 * (double if stand else -double * (not desired.all()))
                 - 2. * no_support - 1.7 * min(1., metrics["slip_mps"])
                 - .20 * width_cost - .24 * jitter - .16 * jerk - .10 * metrics["effort"]
                 - .04 * np.mean(data.qvel[6:] ** 2) - .35 * data.qvel[2] ** 2)
        return float(DT * dense + .08 * stride + .05 * alternate - .09 * shuffle)
