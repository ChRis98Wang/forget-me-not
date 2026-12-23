"""Five ordered targets per leg, shared by native MuJoCo, MJX and the controller."""
import numpy as np

from . import challenges, gait, stair_speed

COUNT = 5
MAX_DISTANCE = 5.
RADIUS = .14
STOP_DISTANCE = .045
APPROACH_DISTANCE = .12
TIMEOUT_KEYS = ("timeout_out", "timeout_wait", "timeout_back", "timeout_cross", "timeout_home")
KEYS = ("waypoint_hit", "waypoint_switch", "waypoint_error_m")


def timeouts(timeout, stage, index, cross):
    """Pre-switch stage is exclusive. Cross-track and home tags can overlap."""
    return dict(timeout_out=timeout & (stage == 0),
                timeout_wait=timeout & (stage == 1),
                timeout_back=timeout & (stage == 2),
                timeout_cross=timeout & (abs(cross) > RADIUS),
                timeout_home=timeout & (stage == 2) & (index == 0))


def generator(seed):
    # Keep route sampling independent of terrain, spawn and sensor draws.
    return np.random.default_rng([seed, 0x5750])


def make_path(terrain, turn, boxes, rng):
    """Home plus five body goals in world XY. Derive stair goals from actual edges."""
    points = np.zeros((COUNT + 1, 2), np.float32)
    points[:, 0] = np.linspace(0., turn, COUNT + 1)
    if terrain in challenges.STAIRS:
        left = boxes[:, 0] - boxes[:, 2]
        right = boxes[:, 0] + boxes[:, 2]
        points[1, 0] = left[0] - .20
        if terrain == "stairs":
            points[2:5, 0] = (boxes[0, 0], boxes[2, 0], left[3] + .22)
        else:
            points[2:5, 0] = (left[3] + .14, right[3] - .14, right[-1] + .18)
    elif terrain == "toys":
        # A narrower fan than the wide toy field. Stay inside the 0.42 m exit
        # boundary with room for tracking error. Finish on a straight segment.
        points[1:5, 1] = rng.uniform(-.20, .20, 4)
        points[5, 1] = points[4, 1]
    return points


def _point(xp, path, index):
    return xp.take_along_axis(path, xp.asarray(index)[..., None, None], axis=-2)[..., 0, :]


def segment(xp, path, index, stage):
    """Point the nose uphill / towards +X even when traversing in reverse."""
    goal = _point(xp, path, index)
    sign = xp.where(stage == 2, -1, 1)
    delta = sign[..., None] * (goal - _point(xp, path, index - sign))
    return goal, delta / xp.linalg.norm(delta, axis=-1, keepdims=True)


def encode(xp, xy, yaw, goal, goal_yaw, remaining):
    """Toy task convention: heading-relative XY, heading error pair, seconds."""
    delta = goal - xy
    gain = xp.minimum(1., MAX_DISTANCE / xp.sqrt((delta**2).sum(axis=-1) + 1e-8))
    c, s = xp.cos(yaw), xp.sin(yaw)
    dx, dy = delta[..., 0], delta[..., 1]
    cmd = xp.stack(((dx*c + dy*s)*gain, (dy*c - dx*s)*gain, xp.sin(goal_yaw-yaw),
                    xp.cos(goal_yaw-yaw), xp.maximum(0., remaining)), axis=-1)
    return xp.asarray(cmd, dtype=xp.float32)


def command(xp, path, index, stage, xy, yaw, remaining):
    goal, forward = segment(xp, path, index, stage)
    return encode(xp, xy, yaw, goal, xp.arctan2(forward[..., 1], forward[..., 0]), remaining)


def _approach(xp, along, speed):
    return xp.where(xp.abs(along) > STOP_DISTANCE, speed*xp.clip(along/APPROACH_DISTANCE, -1., 1.), 0.)


def cruise(xp, cmd, speed, upright, *, forward_cap=None, previous=0.):
    """Increase cruise speed only on clear approaches, using deployable inputs."""
    along = cmd[..., 0]*cmd[..., 3] + cmd[..., 1]*cmd[..., 2]
    cross = cmd[..., 1]*cmd[..., 3] - cmd[..., 0]*cmd[..., 2]
    room = xp.clip((xp.abs(along)-.18)/.32, 0., 1.)
    centered = xp.clip((.12-xp.abs(cross))/.09, 0., 1.)
    aligned = xp.clip((cmd[..., 3]-.98)/.018, 0., 1.)
    gain = room * centered * aligned * stair_speed.upright_gain(xp, upright)
    ceiling = xp.where(along >= 0., .28, .24)
    legacy = speed + xp.maximum(0., ceiling-speed)*gain
    if forward_cap is None:
        return legacy
    # No additional policy input. Only accelerate on a straight, aligned
    # approach with time and distance to brake back to nominal before a gate.
    space = xp.maximum(0., along - RADIUS - gait.DT*forward_cap)
    brake = xp.sqrt(speed**2 + 2.*gait.FAST_ACCEL*space)
    deadline = speed + gait.FAST_ACCEL*xp.maximum(cmd[..., 4] - .2, 0.)
    desired = speed + (forward_cap-speed)*gain
    ramp = xp.maximum(speed, previous + gait.FAST_ACCEL*gait.DT)
    fast = xp.minimum(xp.minimum(desired, ramp), xp.minimum(brake, deadline))
    return xp.where(along >= 0., fast, legacy)


def gait_speed(xp, cmd, speed):
    # Use exactly the five policy inputs, including on hardware. A target
    # behind the robot with unchanged desired heading requests reverse gait.
    along = cmd[..., 0]*cmd[..., 3] + cmd[..., 1]*cmd[..., 2]
    return xp.where(cmd[..., 4] > 0., _approach(xp, along, speed), 0.)


def recovery(xp, cmd):
    """Allow in-place lift when a longitudinal stop would strand the robot.

    Only the deployable local command is available here. Recover heading as
    well, since being close in XY alone does not satisfy the endpoint gate.
    A lateral or yaw request never injects artificial forward/reverse drive.
    """
    along = cmd[..., 0]*cmd[..., 3] + cmd[..., 1]*cmd[..., 2]
    outside = cmd[..., 0]**2 + cmd[..., 1]**2 > RADIUS**2
    return ((cmd[..., 4] > 0.) & (xp.abs(along) <= STOP_DISTANCE)
            & (outside | (cmd[..., 3] < .96)))


def advance(xp, path, index, stage, waited, required, xy, velocity, heading_cos):
    """Consume at most one goal. A missed intermediate point cannot be skipped."""
    index, stage = xp.asarray(index), xp.asarray(stage)
    delta = _point(xp, path, index) - xy
    error = xp.linalg.norm(delta, axis=-1)
    near = error <= RADIUS
    at_end = (index == COUNT) | (index == 0)
    aligned = (xp.abs(delta[..., 0]) <= .08) & (heading_cos > .85)
    hit = (stage != 1) & near & (~at_end | aligned)
    turn = hit & (index == COUNT)
    home = hit & (index == 0)
    waiting = stage == 1
    waited = challenges.dwell(xp, waited, waiting, required, velocity)
    waited = xp.where(waiting & ~near, 0, waited)
    leave = (waiting & near & (waited >= required)) | (turn & (required == 0))
    stage = xp.where(leave, 2, xp.where(turn, 1, stage))
    index = xp.where(leave, COUNT-1, xp.where(hit & ~at_end, index + xp.where(stage == 2, -1, 1), index))
    return stage, index, waited, home, hit, error


def _route_guard(xp, before, xy, f, cross, approaching, rotation, velocity):
    """Bounded training reward in [-.82, .12]. No changes to the command or gates."""
    # Signed closure of excess cross-track error E=max(0, |cross|-14 cm)
    # at up to 15 cm/s. Use the SAME segment before and after the step.
    # A sidestep entirely inside the tube earns and costs zero here.
    delta = xy - before
    prior = cross - (f[..., 0]*delta[..., 1] - f[..., 1]*delta[..., 0])
    closed = xp.maximum(0., xp.abs(prior)-RADIUS) - xp.maximum(0., xp.abs(cross)-RADIUS)
    correction = xp.where(approaching, .12*xp.clip(closed/(.15*gait.DT), -1., 1.), 0.)

    # Apply the two one-sided guards in the exit frame, including on return.
    # Each costs at most .35, scaled by proximity times outward speed.
    y = xp.abs(xy[..., 1])
    edge = xp.clip((y-.26)/.16, 0., 1.)
    outward = xp.clip((y-xp.abs(before[..., 1]))/(.15*gait.DT), 0., 1.)
    # R[0,0] is the actual heading exit test. For a MuJoCo free joint the
    # angular rates are body-local, so dR/dt = R [omega]_x. Include pitch.
    forward = rotation[..., 0, 0]
    rate = rotation[..., 0, 1]*velocity[..., 5] - rotation[..., 0, 2]*velocity[..., 4]
    heading = xp.clip((.8-forward)/.3, 0., 1.)
    worsening = xp.clip(-rate/.5, 0., 1.)
    return correction - .35*(edge*outward + heading*worsening)


def tracking(xp, path, index, stage, before, xy, rotation, velocity, speed, *, challenge=False,
             toy_corridor=False, route_guard=False):
    """Measure both endpoints of this step against the SAME pre-switch goal."""
    goal, f = segment(xp, path, index, stage)
    direction = 1 - stage
    distance = xp.linalg.norm(goal-before, axis=-1)
    distance_gain = distance - xp.linalg.norm(goal-xy, axis=-1)
    # Losing the dwell radius resets the wait counter. Until back inside,
    # reward moving toward the platform goal again instead of standing still.
    hold = (stage == 1) & (distance <= RADIUS)
    progress = .8*distance_gain + .2*direction*(xy[..., 0]-before[..., 0])
    delta = xy-goal
    cross = f[..., 0]*delta[..., 1] - f[..., 1]*delta[..., 0]
    heading = (rotation[..., :2, 0]*f).sum(axis=-1)
    along_v = (velocity[..., :2]*f).sum(axis=-1)
    # If a lateral miss takes us past a goal, reward recovery towards that
    # same goal instead of continuing to drive away at the nominal leg speed.
    along = ((goal-before)*f).sum(axis=-1)
    reference = xp.where(hold, 0., _approach(xp, along, speed))
    if toy_corridor:
        # Score along-segment translation only during travel. A sidestep
        # changes neither this progress term nor the longitudinal speed score.
        # Missed goals still require closing the true 2-D distance.
        approaching = direction*along > STOP_DISTANCE
        advance_v = direction * ((xy-before)*f).sum(axis=-1) / gait.DT
        pace = xp.maximum(xp.abs(reference), .5*speed)
        ratio = xp.where(approaching, advance_v/pace, progress/(speed*gait.DT))
        ratio = xp.where(hold, 0., ratio)
        motion = xp.exp(-((along_v-reference)/.2)**2)
        # The shared -1.5*cross**2 and outer course boundaries still apply.
        lateral_cost = 0.
    else:
        ratio = xp.where(hold, 0., progress/(speed*gait.DT))
        prior = before-goal
        offset = f[..., 0]*prior[..., 1] - f[..., 1]*prior[..., 0]
        correction = xp.where(hold, 0., xp.clip(-1.2*offset, -.14, .14))
        across_v = f[..., 0]*velocity[..., 1] - f[..., 1]*velocity[..., 0]
        lateral_error = across_v-correction
        motion = xp.exp(-((along_v-reference)/.2)**2 - (lateral_error/.22)**2)
        lateral_cost = 6.*cross**2 + .35*(1.-xp.exp(-(lateral_error/.12)**2))
    # A stationary robot beside the target used to earn full speed credit.
    # Only charge slow closure when alongside a missed goal. The cost goes
    # to zero at half nominal speed and is disabled during a valid dwell.
    taper = xp.clip((APPROACH_DISTANCE-xp.abs(along))/(APPROACH_DISTANCE-STOP_DISTANCE), 0., 1.)
    slow = 1.-xp.clip(distance_gain/(.5*speed*gait.DT), 0., 1.)
    stall = xp.where(distance > RADIUS, taper*slow, 0.)
    if toy_corridor:
        # While advancing, ratio already penalizes stalls. Do not charge
        # a second time for a lateral step near the edge of the goal disk.
        stall = xp.where(approaching, 0., stall)
    if challenge:
        # Do not collect dwell credit by drifting back out of the gate.
        valid_hold = hold & (xp.linalg.norm(delta, axis=-1) <= RADIUS)
        travel = challenges.progress_reward(xp, ratio, valid_hold, velocity)
    else:
        travel = .45*xp.clip(ratio, -1., 1.)
    if toy_corridor:
        # Penalize rushing in the commanded direction, not corrective side
        # steps. Measure translation over the interval used for progress.
        excess = advance_v - xp.abs(reference) - .015
        travel = travel - xp.where(approaching, .45*xp.clip(excess/.10, 0., 1.), 0.)
    shaping = travel - .45*stall - lateral_cost - 1.8*(1.-heading)
    if toy_corridor and route_guard:
        shaping = shaping + _route_guard(xp, before, xy, f, cross, approaching, rotation, velocity)
    return motion, cross, heading, shaping


def walk_velocity(xp, cmd, speed, upright, *, forward_cap, previous):
    """Omnidirectional reference from the deployable five numbers, in body axes.

    The deadline encodes pace. A small settling allowance and a deceleration
    zone prevent a near target from demanding a jump in translational speed.
    Yaw is a separate objective; a target behind the sensor need not turn us.
    """
    x, y, sin_yaw, cos_yaw, remaining = (cmd[..., i] for i in range(5))
    distance = xp.sqrt(x*x + y*y + 1.e-10)
    requested = distance / xp.maximum(remaining - 2., .1)
    limit = xp.minimum(forward_cap, xp.maximum(speed, previous + gait.FAST_ACCEL*gait.DT))
    pace = xp.minimum(xp.maximum(speed, requested), limit)
    pace = xp.minimum(pace, distance*2.) * (.5 + .5*stair_speed.upright_gain(xp, upright))
    gain = xp.where((remaining > 0.) & (distance > .035), pace/distance, 0.)
    turn = xp.clip(1.6*xp.arctan2(sin_yaw, cos_yaw), -1.25, 1.25)
    return xp.stack((x*gain, y*gain, xp.where(remaining > 0., turn, 0.)), axis=-1)
