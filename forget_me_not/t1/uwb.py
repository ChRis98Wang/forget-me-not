"""T1 planar localization for five-component waypoint commands.

SimUWB perturbs only the simulated position used by navigation. UWBWaypoint
uses real, timestamped measurements without adding simulation disturbances.
Both combine the latest available XY fix with a current heading estimate.
"""
import math

import numpy as np


_PERIOD = 5  # 10 Hz at 50 Hz control
_MIN_LAG, _MAX_LAG = 2, 5  # At most one packet in flight per lane.
_BIAS = .020
_SIGMA = .015
_HEADING_BIAS = .015


def profile():
    """Simulation assumptions, not calibration for a specific positioning system."""
    return dict(rate_hz=10, transport_ms=[20*i for i in range(_MIN_LAG, _MAX_LAG+1)],
                xy_bias_max_m=_BIAS, xy_noise_std_m=_SIGMA, xy_noise_clip_m=3*_SIGMA,
                heading_bias_max_rad=_HEADING_BIAS, hold="world_xy", heading="current")


class SimUWB:
    """Vectorized 10 Hz captures, delayed delivery and 50 Hz sample-and-hold.

    Reset against a stationary prehistory. A packet from −100 ms is available
    immediately and the first new packet is captured at t=0. Delay is drawn
    independently for each packet. Deliver before overwriting a pending packet
    at the 100 ms boundary. Changing goals must not reset the localization.
    """

    def __init__(self, count, device, seed, randomized=True):
        import torch
        self.randomized = randomized
        self._age = torch.zeros(count, dtype=torch.long, device=device)
        if not randomized:
            return
        # Reset draws never change the noise stream for other active rows.
        self._reset_rng = torch.Generator(device=device).manual_seed(seed + 0x5557)
        self._packet_rng = torch.Generator(device=device).manual_seed(seed + 0x5558)
        self._xy = torch.zeros(count, 2, device=device)
        self._bias = torch.zeros_like(self._xy)
        self._heading_bias = torch.zeros(count, device=device)
        self._pending = torch.zeros_like(self._xy)
        self._lag = torch.zeros_like(self._age)
        self._elapsed = torch.zeros_like(self._age)
        self._draw_tick = 0

    @property
    def age_s(self):
        """Age of the delivered XY fix, including time held between packets."""
        return self._age * .02

    def _packet(self, n, rng):
        import torch
        noise = torch.randn((n, 2), generator=rng, device=self._xy.device)
        lag = torch.randint(_MIN_LAG, _MAX_LAG+1, (n,), generator=rng, device=self._xy.device)
        return noise.clamp_(-3., 3.).mul_(_SIGMA), lag

    def reset(self, ids, xy):
        """Reset selected rows and return the first available XY fixes in metres."""
        import torch
        if not self.randomized or not len(ids):
            return xy
        n = len(ids)
        draw = torch.rand((n, 3), device=self._xy.device, generator=self._reset_rng) * 2. - 1.
        bias = _BIAS * draw[:, :2]
        self._bias[ids] = bias
        self._heading_bias[ids] = _HEADING_BIAS * draw[:, 2]
        anchor = xy.detach().float() + bias
        prior = torch.randn((n, 2), device=self._xy.device, generator=self._reset_rng)
        fix = anchor + _SIGMA * prior.clamp_(-3., 3.)
        self._xy = self._xy.index_copy(0, ids, fix)
        noise, lag = self._packet(n, self._reset_rng)
        self._pending[ids] = anchor + noise
        self._lag[ids] = lag
        self._elapsed[ids] = 0
        self._age[ids] = _PERIOD
        return fix

    def observe(self, xy, yaw, reset=False):
        """Return measured XY and current heading for all lanes.

        Call once per 20 ms step. A reset-only observation does not advance
        the clock for any lane, including those continuing across a partial reset.
        """
        import torch
        if not self.randomized:
            return xy, yaw
        if not reset:
            self._elapsed.add_(1)
            delivered = self._elapsed == self._lag
            self._xy = torch.where(delivered[:, None], self._pending, self._xy)
            self._age = torch.where(delivered, self._elapsed, self._age+1)
            # Each lane captures at most once per five ticks, even if it has
            # an asynchronous reset. Pre-draw once for the block, without a
            # GPU nonzero(), host synchronization or a per-lane Python loop.
            if self._draw_tick == 0:
                self._noise, self._next_lag = self._packet(len(xy), self._packet_rng)
            self._draw_tick = (self._draw_tick + 1) % _PERIOD
            capture = self._elapsed == _PERIOD
            self._pending = torch.where(capture[:, None], xy.detach().float() + self._bias + self._noise,
                                        self._pending)
            self._lag = torch.where(capture, self._next_lag, self._lag)
            self._elapsed.masked_fill_(capture, 0)
        return self._xy, yaw + self._heading_bias


def _point(xy):
    value = np.asarray(xy, dtype=np.float64)
    if value.shape != (2,) or not np.isfinite(value).all():
        raise ValueError("Expected finite XY coordinates in metres")
    return value


class UWBWaypoint:
    """Real packet adapter for T1Controller.step(command=...).

    All times are monotonic seconds in one synchronized clock. XY denotes
    the robot base position after antenna-offset compensation, in the same
    world frame as the goal. Supply current heading in that frame in radians
    from the onboard estimator. UWB is only a position source. The caller
    must handle missing/stale data before issuing another actuator command.
    """

    def __init__(self, max_age_s=.25):
        if not math.isfinite(max_age_s) or max_age_s <= 0.:
            raise ValueError("Expected a positive, finite UWB timeout")
        self.max_age_s = max_age_s
        self.reset()

    def reset(self):
        self._packet = self._last_tick = None

    def _check_age(self, now, stamp):
        if not math.isfinite(now) or now < stamp:
            raise ValueError("Invalid clock or UWB timestamp in the future")
        if now - stamp > self.max_age_s:
            raise TimeoutError("UWB position is stale")

    def update(self, time_s, xy, *, received_s=None):
        """Accept a new fix with its measurement timestamp, never a retimed repeat."""
        if not math.isfinite(time_s) or (self._packet is not None and time_s <= self._packet[0]):
            raise ValueError("Expected strictly increasing UWB measurement timestamps")
        if received_s is not None:
            self._check_age(received_s, time_s)
            if self._packet is not None and self._packet[1] is not None and received_s < self._packet[1]:
                raise ValueError("UWB arrival clock moved backwards")
        self._packet = time_s, received_s, _point(xy).copy()

    def command(self, time_s, yaw, goal_xy, goal_yaw, remaining_s):
        """Reproject the held fix at 50 Hz. Keep full length for controller deadline scaling."""
        packet = self._packet
        if packet is None:
            raise ValueError("First command requires a UWB fix")
        stamp, received_s, xy = packet
        self._check_age(time_s, stamp)
        if received_s is not None and time_s < received_s:
            raise ValueError("UWB packet not yet available at this control tick")
        if self._last_tick is not None and time_s < self._last_tick:
            raise ValueError("Control clock moved backwards")
        if not all(map(math.isfinite, (yaw, goal_yaw, remaining_s))) or remaining_s < 0.:
            raise ValueError("Expected finite headings and nonnegative time remaining")
        dx, dy = _point(goal_xy) - xy
        c, s = math.cos(yaw), math.sin(yaw)
        angle = goal_yaw - yaw
        result = np.array([c*dx+s*dy, c*dy-s*dx, math.sin(angle), math.cos(angle), remaining_s])
        if not np.isfinite(result).all() or np.abs(result).max() > np.finfo(np.float32).max:
            raise ValueError("Waypoint is outside the controller's numeric range")
        self._last_tick = time_s
        return result


class UWBController:
    """50 Hz inference from real sensor packets. No actuator I/O or simulated noise.

    Pass new UWB fixes on the first control tick that can consume them. Use
    the original capture timestamps of UWB and ToF on the same clock as the
    control loop. On any rejected tick, no target is returned. The caller
    must switch to its independent stop path and explicitly reset before reuse.
    """

    def __init__(self, checkpoint, *, device="cpu", uwb_timeout_s=.25, **camera_timing):
        from .inference import T1Controller
        self.controller = T1Controller.from_checkpoint(checkpoint, device=device, **camera_timing)
        if not self.controller.precision_walk or self.controller.camera != "tof_v25":
            raise ValueError("Expected a V25 precision walk controller")
        self.nav = UWBWaypoint(uwb_timeout_s)
        self.faulted = False

    def reset(self):
        self.controller.reset()
        self.nav.reset()
        self.faulted = False

    def step(self, *, time_s, yaw, goal_xy, goal_yaw, remaining_s, omega, gravity, q, qd,
             uwb_xy=None, uwb_time_s=None, depth_m=None, depth_time_s=None):
        """Return 12 target angles in gait.MOTORS order. Omit both fields for a held sensor."""
        if self.faulted:
            raise RuntimeError("Controller fault latched. Reset before restarting")
        self.faulted = True
        if (uwb_xy is None) != (uwb_time_s is None):
            raise ValueError("Provide UWB position and measurement time together")
        if uwb_xy is not None:
            self.nav.update(uwb_time_s, uwb_xy, received_s=time_s)
        command = self.nav.command(time_s, yaw, goal_xy, goal_yaw, remaining_s)
        targets = self.controller.step(time_s=time_s, command=command, omega=omega, gravity=gravity,
                                       q=q, qd=qd, depth_m=depth_m, depth_time_s=depth_time_s)
        self.faulted = False
        return targets
