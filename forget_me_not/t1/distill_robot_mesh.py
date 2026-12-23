"""Exposure-time T1 self-occlusion for the V25 depth sensor.

Each moving link owns a local-space triangle BVH shared across cameras and maps.
The fixed BASELINK shell includes the optical window itself and is excluded.
Joint data is used only to form the image, never as an additional policy input.
"""
from pathlib import Path

import mujoco
import numpy as np
import torch
import warp as wp

from . import depth
from .lab_rays import _FAR, _NEAR, _RAW_H, _RAW_W, _X, _Y


_TILE = wp.constant(16)
_STL = np.dtype([("normal", "<3f"), ("xyz", "<f4", (3, 3)), ("attribute", "<u2")])


def _vertices(path):
    """T1 manufacturer binary STL coordinates are in each link's frame, in metres."""
    raw = path.read_bytes()
    count = int.from_bytes(raw[80:84], "little")
    if not count or len(raw) != 84 + count * _STL.itemsize:
        raise ValueError(f"Expected a complete binary STL for {path.name}")
    points = np.frombuffer(raw, dtype=_STL, offset=84)["xyz"].reshape(-1, 3)
    if not np.isfinite(points).all():
        raise ValueError(f"Non-finite STL vertices in {path.name}")
    return np.ascontiguousarray(points)


@wp.struct
class _Link:
    mesh: wp.uint64
    center: wp.vec3
    half: wp.vec3
    pos: wp.vec3
    rotation: wp.quat
    axis: wp.vec3
    pivot: wp.vec3
    index: int
    ref: float


@wp.struct
class _Camera:
    origin: wp.vec3
    axes: wp.mat33
    mesh: wp.uint64


@wp.func
def _tile_range(mid: float, extent: float, near: float, far: float, fov: float, pixels: int):
    # Conservative projection even when the box straddles the optical origin.
    low, high = mid - extent, mid + extent
    lo = low / (near if low < 0.0 else far)
    hi = high / (near if high > 0.0 else far)
    scale = float(pixels) / (2.0 * fov)
    start = int(wp.floor((wp.clamp(lo, -fov, fov) + fov) * scale)) // _TILE
    end = int(wp.ceil((wp.clamp(hi, -fov, fov) + fov) * scale))
    return start, (wp.min(end, pixels) + _TILE - 1) // _TILE


@wp.kernel(enable_backward=False)
def _prepare(links: wp.array[_Link], q: wp.array2d[float], offsets: wp.array[wp.vec3],
             optical: wp.array[wp.mat33], cameras: wp.array2d[_Camera], tiles: wp.array3d[int]):
    b, leg = wp.tid()
    origin, axes = wp.vec3(offsets[b]), wp.mat33(optical[b])
    for k in range(4):
        i = leg * 4 + k
        link = links[i]
        # Invert MuJoCo's child pose followed by its hinge around the local pivot.
        inv = wp.transpose(wp.quat_to_matrix(link.rotation))
        origin, axes = inv * (origin - link.pos), inv * axes
        if link.index >= 0:
            turn = wp.quat_from_axis_angle(link.axis, link.ref - q[b, link.index])
            inv_turn = wp.quat_to_matrix(turn)
            origin = link.pivot + inv_turn * (origin - link.pivot)
            axes = inv_turn * axes
        cam = _Camera()
        cam.origin = origin
        cam.axes = axes
        cam.mesh = link.mesh
        cameras[b, i] = cam

        # Bin conservative camera-space AABBs. Most limbs are behind the
        # camera. Do not cull using the 25 cm sensor cutoff.
        r = wp.transpose(axes)
        center = r * (link.center - origin)
        half = wp.vec3(0.0)
        for j in range(3):
            half[j] = wp.dot(wp.abs(r[j]), link.half) + 1.0e-6
        far = center[0] + half[0]
        if far > 0.0:
            near = wp.max(center[0] - half[0], 1.0e-9)
            x0, x1 = _tile_range(-center[1], half[1], near, far, _X, _RAW_W)
            y0, y1 = _tile_range(-center[2], half[2], near, far, _Y, _RAW_H)
            for y in range(y0, y1):
                for x in range(x0, x1):
                    wp.atomic_or(tiles, b, y, x, 1 << i)


@wp.kernel(enable_backward=False)
def _composite(cameras: wp.array2d[_Camera], tiles: wp.array3d[int], z: wp.array3d[float],
               normals: wp.array4d[float], rho: wp.array3d[float]):
    b, row, col = wp.tid()
    mask = int(tiles[b, row // _TILE, col // _TILE])
    best = float(z[b, row, col])
    if mask == 0 and best >= _NEAR:
        return
    u = ((float(col) + 0.5) * (2.0 / float(_RAW_W)) - 1.0) * _X
    v = ((float(row) + 0.5) * (2.0 / float(_RAW_H)) - 1.0) * _Y
    ray = wp.vec3(1.0, -u, -v)  # keep the ray parameter in optical-Z metres
    local = wp.vec3(0.0)
    i = int(0)
    while mask != 0 and best >= _NEAR:
        if (mask & 1) != 0:
            cam = cameras[b, i]
            hit = wp.mesh_query_ray(cam.mesh, cam.origin, cam.axes * ray, best)
            if hit.result and hit.t < best:
                best = hit.t
                local = wp.transpose(cam.axes) * hit.normal
                if wp.dot(local, ray) > 0.0:
                    local = -local
        i += 1
        mask = mask >> 1
    if best < _NEAR:
        # A blocked pixel returns no range, never the scene behind the blocker.
        z[b, row, col] = float(_FAR)
        local = wp.vec3(0.0)
        rho[b, row, col] = 0.0
    elif best < z[b, row, col]:
        z[b, row, col] = best
        rho[b, row, col] = 0.25  # synthetic dark casing, not a calibrated IR material
    else:
        return
    normals[b, 0, row, col] = -local[1]
    normals[b, 1, row, col] = -local[2]
    normals[b, 2, row, col] = local[0]


class RobotMesh:
    """Build once on the camera's Warp stream. Reuse independent of the toy map."""

    def __init__(self, model, mesh_dir, device):
        wp.init()
        self.device = wp.get_device(str(device))
        self.meshes, self.triangle_counts = [], {}
        folder = Path(mesh_dir).expanduser()
        links = []
        if model.nq != 21 or model.body("BASELINK").jntadr[0] != 0:
            raise ValueError("Expected a floating T1 with 14 joint angles")
        for leg in ("FL", "FR", "RL", "RR"):
            parent = model.body("BASELINK").id
            for part in ("HIP_ROLL", "HIP_PITCH", "KNEE", "FOOT"):
                body = model.body(f"{leg}_{part}_Link")
                if body.parentid[0] != parent or body.jntnum[0] > 1:
                    raise ValueError(f"Unexpected T1 link hierarchy at {body.name}")
                parent = body.id
                link = _Link()
                link.pos = wp.vec3(body.pos)
                link.rotation = wp.quat(body.quat[[1, 2, 3, 0]])  # wxyz -> xyzw
                link.index = -1  # Fixed front feet.
                if body.jntnum[0]:
                    joint = model.joint(int(body.jntadr[0]))
                    if joint.type[0] != mujoco.mjtJoint.mjJNT_HINGE or joint.qposadr[0] < 7:
                        raise ValueError(f"Expected T1 hinge at {body.name}")
                    link.index = int(joint.qposadr[0]) - 7
                    link.ref = float(model.qpos0[link.index + 7])
                    link.axis, link.pivot = wp.vec3(joint.axis), wp.vec3(joint.pos)
                points = _vertices(folder / (body.name + ".STL"))
                lower, upper = points.min(0), points.max(0)
                link.center = wp.vec3((lower + upper) * .5)
                link.half = wp.vec3((upper - lower) * .5)
                mesh = wp.Mesh(points=wp.array(points, dtype=wp.vec3, device=self.device),
                               indices=wp.array(np.arange(len(points), dtype=np.int32), device=self.device))
                self.meshes.append(mesh)  # Retain the owners behind the device handles.
                self.triangle_counts[body.name] = len(points) // 3
                link.mesh = mesh.id
                links.append(link)
        self.triangle_count = sum(self.triangle_counts.values())
        self.links = wp.array(links, dtype=_Link, device=self.device)

    def render(self, q, offset, optical, z, normals, rho, stream):
        """Composite in place before sensor DR, using packed exposure-time qpos[7:].

        offset and optical map the forward/left/up camera into BASELINK. Scene
        hits must still include any raw depths below the sensor's near limit.
        """
        b, h, w = len(q), depth.V25_HEIGHT, depth.V25_WIDTH
        if (q.shape != (b, 14) or offset.shape != (b, 3) or optical.shape != (b, 3, 3)
                or z.shape != (b, h, w) or rho.shape != z.shape or normals.shape != (b, 3, h, w)):
            raise ValueError("Expected T1 joint angles [B,14], packed camera poses and raw V25 images")
        tensors = q, offset, optical, z, normals, rho
        if any(t.dtype != torch.float32 or t.device != torch.device(str(self.device)) for t in tensors):
            raise ValueError("Expected float32 camera tensors on the robot mesh device")
        if not b:
            return
        with wp.ScopedStream(stream, sync_enter=False):
            cameras = wp.empty((b, 16), dtype=_Camera, device=self.device)
            tiles = wp.zeros((b, (h + _TILE - 1) // _TILE, (w + _TILE - 1) // _TILE),
                             dtype=wp.int32, device=self.device)
            wp.launch(_prepare, (b, 4), device=self.device, stream=stream,
                      inputs=[self.links, wp.from_torch(q), wp.from_torch(offset.contiguous(), dtype=wp.vec3),
                              wp.from_torch(optical.contiguous(), dtype=wp.mat33)], outputs=[cameras, tiles])
            wp.launch(_composite, z.shape, device=self.device, stream=stream,
                      inputs=[cameras, tiles], outputs=[wp.from_torch(t) for t in (z, normals, rho)])
            del cameras, tiles
