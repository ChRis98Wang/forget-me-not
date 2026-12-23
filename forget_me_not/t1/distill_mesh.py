"""Static Toy scene as a single triangle BVH shared by all distillation lanes.

Geometry is built once per map from the same metres and shape IDs as ToyCamera.
The V25 pipeline uses normals and synthetic reflectance only for ToF
corruption. The student's sole visual input remains a depth image.
"""
from functools import lru_cache

import numpy as np
import torch
import warp as wp

from . import depth
from .lab_rays import _FAR, _NEAR, _RAW_H, _RAW_W, _X, _Y


# At 4 cm radius the sagitta of a 64-sided section is under 0.05 mm.
_SIDES = 64
_ANGLE = np.arange(_SIDES) * (2.0 * np.pi / _SIDES)
_CIRCLE = np.column_stack((np.cos(_ANGLE), np.sin(_ANGLE)))
_CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                     [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
_BOX = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                 [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                 [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], np.int32)


@lru_cache(maxsize=3)
def _triangles(rings):
    """Stitch successive circular rings with outward winding and two pole fans."""
    idx = np.arange(rings * _SIDES, dtype=np.int32).reshape(rings, _SIDES)
    nxt = np.roll(idx, -1, axis=1)
    pole = np.full(_SIDES, idx.size, np.int32)
    return np.concatenate((
        np.stack((idx[:-1], nxt[:-1], idx[1:]), axis=-1).reshape(-1, 3),
        np.stack((nxt[:-1], nxt[1:], idx[1:]), axis=-1).reshape(-1, 3),
        np.stack((pole, nxt[0], idx[0]), axis=-1),
        np.stack((pole + 1, idx[-1], nxt[-1]), axis=-1),
    ))


def _solid(kind, half):
    if kind == 0:
        return _CORNERS * half, _BOX
    axis = 2 if kind < 3 else kind - 3
    if kind == 1:  # Cylinder. End fans are flat disks.
        radii = np.array([half[0], half[0]])
        levels = np.array([-half[2], half[2]])
        end = half[2]
    else:
        # Sweep a sphere along a finite shaft. The XML half-extent already
        # includes the end caps. A sphere needs just one equatorial ring.
        r = half[0] if kind == 2 else min(half)
        shaft = 0.0 if kind == 2 else half[axis] - r
        n = _SIDES // 4
        latitude = np.arange(1 - n, n) * (0.5 * np.pi / n)
        if shaft > 0.0:
            latitude = np.insert(latitude, n, 0.0)
        radii = r * np.cos(latitude)
        levels = r * np.sin(latitude)
        levels[:n] -= shaft
        levels[n:] += shaft
        end = shaft + r
    vertices = np.empty((len(levels) * _SIDES + 2, 3))
    vertices[:-2, :2] = (radii[:, None, None] * _CIRCLE).reshape(-1, 2)
    vertices[:-2, 2] = np.repeat(levels, _SIDES)
    vertices[-2:] = [[0., 0., -end], [0., 0., end]]
    # Cyclic axis permutations preserve face winding.
    return np.roll(vertices, axis - 2, axis=1), _triangles(len(levels))


def _geometry(layout):
    rows = np.asarray(layout, dtype=np.float32)
    if rows.shape == (0,):
        rows = rows.reshape(0, 6)
    if rows.ndim != 2 or rows.shape[1] != 6 or not np.isfinite(rows).all():
        raise ValueError("Expected finite Toy layout rows [x,y,a,b,h,kind]")
    if (rows[:, 2:5] <= 0).any() or not np.isin(rows[:, 5], np.arange(6)).all():
        raise ValueError("Expected positive Toy dimensions and shape IDs 0 to 5")
    # V25 sees a finite floor with the same 5 x 3 m half-extents as Toy.
    vertices = [_CORNERS[:4] * (5., 3., 0.)]
    faces = [np.array([[0, 1, 2], [0, 2, 3]], np.int32)]
    owners = [np.full(2, -1, np.int32)]
    offset = 4
    for i, (x, y, a, b, h, kind) in enumerate(rows):
        points, triangles = _solid(int(kind), (a, b, 0.5 * h))
        vertices.append(points + (x, y, 0.5 * h))
        faces.append(triangles + offset)
        owners.append(np.full(len(triangles), i, np.int32))
        offset += len(points)
    return (np.concatenate(vertices).astype(np.float32),
            np.concatenate(faces).reshape(-1), np.concatenate(owners))


@wp.kernel(enable_backward=False)
def _raycast(origin: wp.array[wp.vec3], optical: wp.array[wp.mat33], ids: wp.array[wp.int64],
             mesh: wp.uint64, owners: wp.array[wp.int32], keep_near: bool, z: wp.array3d[float],
             normals: wp.array4d[float], rho: wp.array3d[float]):
    b, row, col = wp.tid()
    u = ((float(col) + 0.5) * (2.0 / float(_RAW_W)) - 1.0) * _X
    v = ((float(row) + 0.5) * (2.0 / float(_RAW_H)) - 1.0) * _Y
    r = optical[b]
    # Leave the ray unnormalized so t is forward-axis depth in metres.
    d = r * wp.vec3(1.0, -u, -v)
    hit = wp.mesh_query_ray(mesh, origin[b], d, float(_FAR))
    best, local, albedo = float(_FAR), wp.vec3(0.0), float(0.0)
    # Test the near cutoff AFTER the closest-hit query. A blind-zone object
    # occludes the scene behind it even when it cannot return a valid range.
    if hit.result and hit.t > 0.0 and (keep_near or hit.t >= _NEAR):
        i = owners[hit.face]
        if i >= 0 or d[2] < 0.0:
            best = hit.t
            local = wp.transpose(r) * hit.normal
            albedo = 0.55
            if i >= 0:
                albedo = 0.12 + 0.8 * float((i * 37 + int(ids[b]) * 13 + 19) % 101) / 100.0
    z[b, row, col] = best
    normals[b, 0, row, col] = -local[1]
    normals[b, 1, row, col] = -local[2]
    normals[b, 2, row, col] = local[0]
    rho[b, row, col] = albedo


class SceneMesh:
    """Build under the camera's Warp stream. Borrow the same stream for launches."""

    def __init__(self, layout, device):
        wp.init()
        vertices, indices, owners = _geometry(layout)
        device = str(device)
        self.mesh = wp.Mesh(points=wp.array(vertices, dtype=wp.vec3, device=device),
                            indices=wp.array(indices, dtype=wp.int32, device=device))
        self.owners = wp.array(owners, dtype=wp.int32, device=device)
        self.device = torch.device(str(self.mesh.device))

    def render(self, origin, optical, ids, stream, *, keep_near=False):
        """Return V25 Z [B,H,W], optical normals [B,3,H,W], reflectance [B,H,W].

        When compositing another mesh, retain blind-zone hits for the depth
        test and let the caller apply the V25 near cutoff to the final image.
        """
        b = ids.numel()
        if ids.ndim != 1 or origin.shape != (b, 3) or optical.shape != (b, 3, 3):
            raise ValueError("Expected packed camera poses and lane IDs")
        if origin.dtype != torch.float32 or optical.dtype != torch.float32 or ids.dtype != torch.int64:
            raise TypeError("Expected float32 camera poses and int64 lane IDs")
        if any(t.device != self.device for t in (origin, optical, ids)):
            raise ValueError("Mesh and camera tensors must share a device")
        z = origin.new_empty((b, depth.V25_HEIGHT, depth.V25_WIDTH))
        normals = origin.new_empty((b, 3, *z.shape[1:]))
        rho = torch.empty_like(z)
        if b:
            wp.launch(_raycast, dim=z.shape, device=self.mesh.device, stream=stream,
                      inputs=[wp.from_torch(origin.contiguous(), dtype=wp.vec3),
                              wp.from_torch(optical.contiguous(), dtype=wp.mat33),
                              wp.from_torch(ids.contiguous()), self.mesh.id, self.owners, keep_near],
                      outputs=[wp.from_torch(t) for t in (z, normals, rho)])
        return z, normals, rho
