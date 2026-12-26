"""Pelvis-local forward kinematics and IMU-only Q1 navigation odometry."""

from pathlib import Path
from xml.etree import ElementTree as ET

import torch
from torch import Tensor

from q1_core.contract import DT, JOINTS, SOLE_CENTER
from q1_core.prepare import FOOT_BODIES, load_model


def _numbers(element: ET.Element, field: str, default: str) -> tuple[float, ...]:
    return tuple(map(float, element.get(field, default).split()))


def _rotation(quaternion: Tensor) -> Tensor:
    w, x, y, z = (quaternion / quaternion.norm(dim=-1, keepdim=True)).unbind(dim=-1)
    return torch.stack((
        1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y),
    ), dim=-1).unflatten(-1, (3, 3))


def _leg_chains(root: ET.Element) -> list[list[ET.Element]]:
    pelvis = root.find("worldbody/body[@name='pelvis']")
    if pelvis is None:
        raise ValueError("Q1 model requires a pelvis body")
    parents = {child: body for body in pelvis.iter("body") for child in body.findall("body")}
    chains = []
    for name in FOOT_BODIES:
        body = pelvis.find(f".//body[@name='{name}']")
        if body is None:
            raise ValueError(f"Q1 model requires {name}")
        chain = []
        while body is not pelvis:
            chain.append(body)
            body = parents[body]
        chains.append(chain[::-1])
    if len(chains[0]) != len(chains[1]):
        raise ValueError("Q1 legs must have matching kinematic chain lengths")
    return chains


class Odometry:
    """Track start-local planar position and heading from 22 encoders and an IMU."""

    def __init__(self, model_path: str | Path, num_envs: int, device: str | torch.device):
        chains = _leg_chains(ET.fromstring(load_model(model_path)))
        joints = [[body.find("joint") for body in chain] for chain in chains]
        if any(joint is None or joint.get("type", "hinge") != "hinge" for chain in joints for joint in chain):
            raise ValueError("Q1 leg chains require one revolute joint per link")

        def vectors(chains, name, default):
            values = [[_numbers(element, name, default) for element in chain] for chain in chains]
            return torch.tensor(values, dtype=torch.float32, device=device)

        self.joint_indices = torch.tensor([[JOINTS.index(joint.attrib["name"]) for joint in chain]
                                           for chain in joints], device=device)
        self.offset = vectors(chains, "pos", "0 0 0")
        self.pivot = vectors(joints, "pos", "0 0 0").unsqueeze(-1)
        self.reference = vectors(joints, "ref", "0").squeeze(-1)
        self.rest = _rotation(vectors(chains, "quat", "1 0 0 0"))
        axis = vectors(joints, "axis", "0 0 1")
        axis = axis / axis.norm(dim=-1, keepdim=True)
        x, y, z = axis.unbind(dim=-1)
        zero = torch.zeros_like(x)
        cross = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), dim=-1).unflatten(-1, (3, 3))
        self.axis_projection = self.rest @ (axis[..., None] * axis[..., None, :])
        self.axis_cross = self.rest @ cross
        self.sole_center = torch.as_tensor(SOLE_CENTER, dtype=torch.float32, device=device)
        self.xy = self.offset.new_zeros((num_envs, 2))
        self.yaw = self.offset.new_zeros(num_envs)
        self.last_feet = self.offset.new_zeros((num_envs, 2, 3))
        self.started = self.offset.new_zeros(num_envs, dtype=torch.bool)

    @torch.no_grad()
    def reset(self, ids: Tensor) -> None:
        self.xy[ids] = 0.0
        self.yaw[ids] = 0.0
        self.last_feet[ids] = 0.0
        self.started[ids] = False

    def _feet(self, q: Tensor) -> Tensor:
        angles = q[:, self.joint_indices] - self.reference
        cosine = angles.cos()[..., None, None]
        sine = angles.sin()[..., None, None]
        local_rotation = self.rest * cosine + (1.0 - cosine) * self.axis_projection + sine * self.axis_cross
        local_pos = self.offset + ((self.rest - local_rotation) @ self.pivot).squeeze(-1)
        position = local_pos[:, :, 0]
        rotation = local_rotation[:, :, 0]
        # Traverse the fixed leg depth with all environments and both feet in parallel.
        for link in range(1, local_pos.shape[2]):
            position = position + (rotation @ local_pos[:, :, link, :, None]).squeeze(-1)
            rotation = rotation @ local_rotation[:, :, link]
        return position + rotation @ self.sole_center

    @torch.no_grad()
    def step(self, ids: Tensor, imu: Tensor, q: Tensor) -> tuple[Tensor, Tensor]:
        """Advance selected rows with sensor packets already sliced to match ids."""
        up = -imu[:, 3:]
        up = up / up.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        side = torch.stack((torch.zeros_like(up[:, 0]), up[:, 2], -up[:, 1]), dim=-1)
        side = side / side.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        level = torch.stack((torch.cross(side, up, dim=-1), side, up), dim=-2)
        local_feet = self._feet(q) @ level.transpose(1, 2)

        started = self.started[ids]
        yaw_rate = (up[:, 1:] * imu[:, 1:3]).sum(dim=-1) / (1.0 - up[:, 0].square()).clamp_min(0.36)
        yaw = self.yaw[ids] + yaw_rate.clamp(-4.0, 4.0) * (DT * started)
        sine, cosine = yaw.sin()[:, None], yaw.cos()[:, None]
        x, y, z = local_feet.unbind(dim=-1)
        feet = torch.stack((cosine * x - sine * y, sine * x + cosine * y, z), dim=-1)

        last_feet = self.last_feet[ids]
        # A lower foot is more likely to be stationary during the control interval.
        height = (feet[..., 2] + last_feet[..., 2]) * 0.5
        weight = (-height / 0.009).softmax(dim=1)
        delta = ((last_feet[..., :2] - feet[..., :2]) * weight[..., None]).sum(dim=1)
        xy = self.xy[ids] + delta.clamp(-0.026, 0.026) * started[:, None]

        self.xy[ids] = xy
        self.yaw[ids] = yaw
        self.last_feet[ids] = feet
        self.started[ids] = True
        return xy, yaw
