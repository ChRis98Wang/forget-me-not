"""Frozen Toy Waypoint teacher. Only the training runner needs the Toy checkout."""

import hashlib

import torch


def _load_network(model, weights, name):
    if not isinstance(weights, dict):
        raise ValueError(f"Missing Toy teacher {name} weights")
    try:
        model.load_state_dict(weights, strict=True)
    except RuntimeError as exc:
        raise ValueError(f"Incompatible Toy teacher {name} weights: {exc}") from exc
    for key, value in model.state_dict().items():
        if not torch.isfinite(value).all() or (key.endswith(".var") and (value < 0).any()):
            raise ValueError(f"Invalid Toy teacher {name}.{key}")
    return model.eval().requires_grad_(False)


def load_teacher(path, *, risk=False):
    """Validate the inference contract before allocating a Lab scene or GPU weights."""
    from t1.domain import check_checkpoint
    from t1.gait import gait_settings
    from .distill_course import gait_name

    # Use the same open inode if a running trainer replaces latest.pt.
    with open(path, "rb") as source:
        fingerprint = hashlib.file_digest(source, "sha256").hexdigest()
        source.seek(0)
        ck = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(ck, dict) or ck.get("format") != "qyro_t1_tgi_v1":
        raise ValueError("Expected a Toy qyro_t1_tgi_v1 checkpoint")
    check_checkpoint(ck, "deploy")
    task, learner, record = ck.get("task"), ck.get("learner"), ck.get("record", {})
    if not all(isinstance(section, dict) for section in (task, learner, record)):
        raise ValueError("Incomplete Toy teacher checkpoint")
    # Both fields describe the layout used to train the saved policy.
    # contact_curriculum and block_next_toys can already point to the next map.
    counts = [d["toys"] for d in (task, record) if "toys" in d]
    if any(type(n) is not int or n < 0 or n != counts[0] for n in counts):
        raise ValueError("Invalid or inconsistent teacher toy counts in task and record")
    if learner.get("action_contract") != "world_ik_v1":
        raise ValueError("Expected a Toy world_ik_v1 teacher")
    speed = task.get("speed", .2)
    if not isinstance(task.get("gait"), str):
        raise ValueError("Teacher checkpoint must specify its gait")
    gait = gait_name(speed, task["gait"])
    expected = gait_settings(gait, teacher_speed=speed)
    if any(task.get(k) != v for k, v in expected.items()):
        raise ValueError("Expected the teacher gait preset, including its timing")
    # A window boundary can announce a faster NEXT clock. It does not
    # describe the action sequence at which these weights were trained.
    for field, key in (("teacher_speed", "speed"), ("gait", "gait"),
                       ("gait_hz", "frequency"), ("stance_duty", "duty")):
        if field in record and record[field] != expected[key]:
            raise ValueError(f"Teacher record {field} disagrees with the saved gait preset")
    if (ck.get("waypoint_mode") != "fan" or ck.get("continue_on_contact") is not True
            or ck.get("wheel_kd") != .5 or ck.get("toy_limit_n") != .5):
        raise ValueError("Expected continuing fan waypoints, 0.5 wheel damping and a 0.5 N contact limit")
    warmup = ck.get("warmup")
    iteration = ck.get("iteration")
    if (not isinstance(warmup, dict) or type(iteration) is not int
            or any(type(warmup.get(k)) is not int or not 0 <= warmup[k] < iteration
                   for k in ("wm_only_iters", "fpm_bootstrap"))
            or learner.get("fpm_active") is not True
            or record.get("training_phase", "learned_scan") != "learned_scan"):
        raise ValueError("Teacher must have finished WM and FPM warm-up with learned scans active")
    return Teacher(iteration, task, learner, record, fingerprint, risk=risk)


class Teacher:
    """Carry frozen networks across layouts. Each scene owns its own planner state."""

    def __init__(self, iteration, task, learner, record, fingerprint, *, risk=False):
        from t1.eth.foothold import FootholdPredictor
        from t1.eth.networks import Policy

        self.sha256 = fingerprint
        self.iteration = iteration
        self.toys = task.get("toys", record.get("toys"))
        self.toy_shapes = record.get("toy_shapes", "classic")
        if self.toy_shapes not in ("classic", "rich"):
            raise ValueError("Unknown teacher toy shapes")
        self.adaptive_speed = record.get("adaptive_speed", False)
        if type(self.adaptive_speed) is not bool:
            raise ValueError("Invalid teacher adaptive speed flag")
        self.fan_fov_deg = record.get("fan_fov_deg", 60)
        self.finish_lead_m = record.get("finish_lead_m", 0.)
        self.settings = dict(task)
        self.frequency = task["frequency"]
        self.event_weight = record.get("event_weight", 2.5)
        self.risk_feedback = record.get("risk_feedback", "on")
        self.risk, self.risk_mix = None, 0.
        self.physics_mode = learner.get("physics_mode", "baseline")
        # For world_ik_v1, SmoothPolicy.forward uses Policy directly. Its legacy
        # lift term only applies to old 54D observations. Extra = 4*9*9 + 16.
        # Do not consume student RNG state or restore WM, critic or optimizers.
        with torch.random.fork_rng(devices=[]):
            self.policy = _load_network(Policy(56, 340, (512, 256, 128)), learner.get("policy"), "policy")
            self.fpm = _load_network(FootholdPredictor(56, (128, 128)), learner.get("fpm"), "fpm")
            if risk and "contact_risk" in learner:
                from t1.contact_risk import ContactRisk

                head = _load_network(ContactRisk(), learner["contact_risk"], "contact_risk")
                # Freeze the confidence once on CPU. Old and untrained teachers
                # supervise with measured contacts alone, never fake negatives.
                self.risk_mix = float(head.mix())
                if self.risk_mix > 0:
                    self.risk = head

    def bind(self, legs):
        from t1.gait import gait_key
        from t1.learner import Learner

        if (gait_key(legs.settings) != gait_key(self.settings) or legs.task.waypoint_mode != "fan"
                or legs.task.patch.shape != (81, 2)):
            raise ValueError("Toy scene differs from teacher gait, waypoint or 9x9 scan contract")

        class FrozenActor(Learner):
            """Use Toy's original act, proprio and scan functions without a training learner."""

            def __init__(self, task, policy, fpm):
                self.task, self.policy, self.fpm = task, policy, fpm
                self.world_ik = self.fpm_active = True
                self.legacy = self.coarse_scan = False

        legs.agent = FrozenActor(legs.task, self.policy.to(legs.device), self.fpm.to(legs.device))
        legs.risk = self.risk.to(legs.device) if self.risk is not None else None

    @torch.no_grad()
    def angles(self, legs, measured):
        """Label the cached (possibly delayed) observation with the pre-actuator-delay command."""
        from t1.world_reference import limit_action

        if getattr(legs.agent, "policy", None) is not self.policy or legs.agent.task is not legs.task:
            raise RuntimeError("Bind the teacher to this Toy scene before requesting labels")
        encoded = legs.agent.act(measured, legs.prev, legs.phase, legs.held,
                                 route=legs.route, remaining=legs.remaining, noise_std=0.)
        task = legs.task
        phase = task.advance(legs.phase)
        target = task.targets(phase, limit_action(task, phase, encoded)).clamp(legs.lo, legs.hi)
        # Mirror LegControl.process_actions, including its explicit emergency hold.
        hold = legs.qpos[:, 7:].index_select(1, legs.actuated)
        return torch.where(legs.external_block[:, None], hold, target)

    @torch.no_grad()
    def plan_step(self, legs, measured, before, prev, phase, held, route, remaining, external_block):
        """Compute both plans in one batch. All changing inputs are explicit for graph replay."""
        from t1 import leg_ik, world_reference

        task, agent = legs.task, legs.agent
        if getattr(agent, "policy", None) is not self.policy or agent.task is not task:
            raise RuntimeError("Bind the teacher to this Toy scene before requesting labels")
        # Toy acts on delayed sensors but updates the next lock from the true
        # state. Keep those rows independent even when a foot just lifted off.
        states = tuple(torch.cat((sensor, actual)) for sensor, actual in zip(measured, before))
        decision, next_held = world_reference.prepare(
            task, states, torch.cat((phase, phase)), torch.cat((held, held)),
            route=torch.cat((route, route)),
        ).chunk(2)
        obs = agent.proprio(measured, prev, phase, remaining, route=route)
        residual = self.policy(obs, agent._scan(measured, obs, decision=decision))
        encoded = world_reference.compose(task, measured, phase, decision, residual)[0]

        # Same arithmetic as limit_action and task.targets, sharing the gait
        # reference. Do not clamp the combined world IK action to [-1, 1].
        upcoming = task.advance(phase)
        nominal = task.gait.reference(upcoming)
        lo, hi = leg_ik.limits(encoded)
        bounded = encoded.clamp((lo.flatten() - nominal) / task.scale, (hi.flatten() - nominal) / task.scale)
        target = (nominal + task.scale * bounded).clamp(legs.lo, legs.hi)
        hold = before[4].index_select(1, legs.actuated)
        angles = torch.where(external_block[:, None], hold, target)
        return angles, next_held, ~task.gait.clock(upcoming)[0]


def _swept_probes(task, before, after):
    """Batch Toy's two whole-body FK passes and both swept clearance queries."""
    from t1 import robot

    p, rotation, q = (torch.cat((before[i], after[i])) for i in (0, 1, 4))
    _, points, radii = robot.toy_probes(p, rotation, q, whole_body=True)
    a, b = points.chunk(2)
    # Match contact_geometry.sweep_with_endpoint. The first 20 probes
    # also sample both quarter times. The remaining bodies use two times.
    start, end = a[..., :20, :], b[..., :20, :]
    coarse = torch.stack(((a + b) * .5, b), -3)
    fine = torch.stack((torch.lerp(start, end, .25), torch.lerp(start, end, .75)), -3)
    gaps = task.toy_field.query(torch.cat((coarse, fine), -2))
    coarse_gap, fine_gap = gaps.split((radii.numel(), 20), -1)
    coarse_gap = coarse_gap - radii
    distal = torch.minimum(coarse_gap[..., :20], fine_gap - radii[:20])
    return torch.cat((distal.amin(-2), coarse_gap[..., 20:].amin(-2)), -1)


@torch.no_grad()
def supervision_targets(task, before, after, episode, *, terrain, contact, risk, fast=False):
    """Detached training labels for the executed interval, before auto-reset."""
    targets = {}
    if terrain:
        from t1.eth.rotations import yaw_mat

        # Same 9x9 heading-aligned grid as Toy, centred on the actual pre-step
        # feet. Query world height in metres without the policy's base-z offset.
        feet = task.feet(before)[..., :2]
        patch = task.patch @ yaw_mat(before[1])[..., :2, :2].transpose(-1, -2)
        xy = feet.unsqueeze(-2) + patch.unsqueeze(-3)
        targets["terrain_target"] = task.hm.query(xy).flatten(-2)
    if contact:
        # Continuing contact counts on every 20 ms interval, even when the
        # debounced event counter stays at zero.
        targets["contact_target"] = (episode["toy_contact_s"] > 0).float()
        if risk is not None and task.toy_field is not None:
            from t1.contact_geometry import grouped_gaps

            # Reproduce the frozen head's real-transition training features
            # for either controller. Keep its probability separate from mix().
            probes = (_swept_probes(task, before, after) if fast
                      else task.path_clearance(before, after, sweep=True)[2])
            targets["teacher_risk"] = risk(grouped_gaps(probes)).sigmoid()
    return targets


@torch.no_grad()
def encode_command(legs, q_command):
    """Re-encode the executed 12D command for Toy history before advancing the phase."""
    if q_command.shape != legs.prev.shape or q_command.shape[-1] != 12:
        raise ValueError("Expected a batch of 12 commanded joint angles in FL/FR/RL/RR order")
    task = legs.task
    nominal = task.gait.reference(task.advance(legs.phase))
    # The IK contribution can take the combined action outside the unit box.
    return (q_command - nominal) / task.scale
