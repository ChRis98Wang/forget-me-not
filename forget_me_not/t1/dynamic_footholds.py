"""V7 query coordinates in the heading frame at camera delivery.

Only the controller's phase, measured joints, IMU and blended twist enter
this module. The two rear joints roll passively. Track centres describe
where the legs carry the wheels, without prescribing their rotation.
"""
import math

import torch

from . import gait


def _project(x, y, vx, vy, rate, t):
    """Integrate a constant body twist and rotate the future contact into today's frame."""
    angle = rate*t
    c, s = angle.cos(), angle.sin()
    half = .5*angle
    distance = t * torch.sinc(half / math.pi)
    dx = distance * (half.cos()*vx - half.sin()*vy)
    dy = distance * (half.sin()*vx + half.cos()*vy)
    return torch.stack((c*x - s*y + dx, s*x + c*y + dy), -1)


def _wheel_centres(p, sign):
    # The site lies on the passive spin axis. Its offset is invariant to spin.
    roll, pitch, knee = p[:, 12:18].reshape(-1, 2, 3).unbind(-1)
    pitch = pitch + float(gait.HOME[7])
    knee = knee + float(gait.HOME[8])
    x = -.1732 - .235*pitch.sin() - .245*(pitch+knee).sin()
    down = .235*pitch.cos() + .245*(pitch+knee).cos()
    side = .077215*sign - .00015
    y = .057*sign + side*roll.cos() + down*roll.sin()
    z = side*roll.sin() - down*roll.cos()
    # Level the measured base with projected gravity. World yaw is unnecessary.
    gx, gy, gz = p[:, 3:6].unbind(-1)
    cp = torch.hypot(gy, gz).clamp_min(1.e-5)
    lateral = (-gz[:, None]*y + gy[:, None]*z) / cp[:, None]
    vertical = (-gy[:, None]*y - gz[:, None]*z) / cp[:, None]
    return torch.stack((cp[:, None]*x + gx[:, None]*vertical, lateral), -1)


@torch.no_grad()
def query_geometry(proprio, twist, frequency=1.65, duty=.60):
    """[B,4,2] patch centres and [B,2,5,2] wheel tracks at 50 ms intervals."""
    vx, vy, wz = twist.split(1, -1)
    speed = (vx.square()+vy.square()+(.23*wz).square()).sqrt().clamp_max(1.)
    phase = torch.atan2(proprio[:, -2:-1], proprio[:, -1:]) / (2.*math.pi)
    hz = frequency + max(0., 3.5-frequency)*((speed-.28)/.72).clamp(0., 1.)
    scale = (speed/.2).clamp_max(1.)
    sign = torch.stack((torch.ones_like(vx[:, 0]), -torch.ones_like(vx[:, 0])), -1)
    bias = (.055 + .020*(vy/speed.clamp_min(1.e-6)).square()) * scale

    def strokes(x, y):
        forward = (vx-wz*y)*duty/hz
        return (torch.where(forward > 0., 2.*forward, forward).clamp(-.18, .18),
                ((vy+wz*x)*duty/hz).clamp(-.115, .115))

    # Same diagonal offsets and support transition as gait.walk_ik.
    u = phase + .25*(1.-sign) - .5*(duty-.5)
    # Centre the query on the 100..180 ms scoring interval. A late
    # touchdown should not displace the patch beyond the preview. The
    # forward IK overshoots measured contacts by about 1 cm at 0.2 m/s.
    eta = ((1.-duty-u).remainder(1.)/hz).clamp_max(.18)
    fx, fy = strokes(.18, .16615*sign)
    front = _project(.18-bias+.5*fx, .16615*sign+.5*fy, vx, vy, wz, eta)
    front[..., 0] -= .06*vx.clamp(0., .2)

    # Follow the nominal swing and stance of each rear leg. At time zero
    # anchor the track at the measured wheel axis. Relax the residual over 200 ms.
    t = torch.arange(5, device=twist.device, dtype=twist.dtype)*.05
    rear_phase = (u[..., None]+.5+hz[..., None]*t).remainder(1.)
    swing = (rear_phase/(1.-duty)).clamp_max(1.)
    progress = torch.where(rear_phase >= 1.-duty, (1.-rear_phase)/duty,
                           swing.square()*(3.-2.*swing)) - .5
    rear_y = .134215*sign-.00015
    rx, ry = strokes(-.18, rear_y)
    x = (-.18-bias)[..., None] + progress*rx[..., None]
    y = rear_y[..., None] + progress*ry[..., None]
    path = _project(x, y, vx[..., None], vy[..., None], wz[..., None], t)
    residual = _wheel_centres(proprio, sign) - path[:, :, 0]
    path = path + residual[:, :, None]*(1.-t/.2)[:, None]
    # The forward gait doubles the nominal X stroke. On the passive
    # wheels this puts the support prediction too far aft. Flat-ground
    # MuJoCo calibration, bounded to 27 mm and zero at the measured origin.
    path[..., 0] += (2./3.) * vx.clamp(0., .2)[..., None] * t
    centres = torch.cat((front, path[:, :, 3]), 1)
    return centres, path


def wheel_tracks(path):
    """Seven possible lateral adjustments per leg, ramped from the same current support."""
    dx = torch.arange(-3, 4, device=path.device, dtype=path.dtype)*.02
    ramp = torch.arange(5, device=path.device, dtype=path.dtype)*.25
    lateral = dx[:, None]*ramp
    return path[:, :, None] + torch.stack((torch.zeros_like(lateral), lateral), -1)
