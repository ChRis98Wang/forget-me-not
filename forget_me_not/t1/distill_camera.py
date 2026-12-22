"""FMN V25 camera on the frozen Toy teacher's actual static scene.

All lanes share the seed's geometry. One Warp BVH serves the whole batch.
Only depth and a per-lane frame flag leave this sensor.
"""
from contextlib import nullcontext

import numpy as np
import torch
import warp as wp

from . import depth, lab_rays, lab_tof, vision_dr as vision
from .lab_rays import _FAR, _NEAR, _RAW_H, _RAW_W, _X, _Y


@wp.func
def _chord(rel: wp.vec3, direction: wp.vec3, radius: float):
    # Closest approach avoids cancellation for distant, small spheres.
    a = wp.dot(direction, direction)
    if a > 1.0e-16:
        mid = -wp.dot(direction, rel) / a
        delta = rel + direction * mid
        chord2 = radius * radius - wp.dot(delta, delta)
        if chord2 >= 0.0:
            return mid, wp.sqrt(chord2 / a)
    return 0.0, -1.0


@wp.func
def _round_hit(o: wp.vec3, d: wp.vec3, center: wp.vec3, radius: float,
               cylinder: bool, best: float, face: wp.vec3):
    # Intersect the sphere, or project to XY for the cylindrical wall.
    rel = o - center
    direction = d
    if cylinder:
        rel = wp.vec3(rel[0], rel[1], 0.0)
        direction = wp.vec3(d[0], d[1], 0.0)
        if wp.abs(d[2]) > 1.0e-9:
            for sign in range(2):
                nz = float(2 * sign - 1)
                t = (center[2] * (1.0 + nz) - o[2]) / d[2]
                delta = rel + direction * t
                if t > 0.0 and t < best and wp.dot(delta, delta) <= radius * radius:
                    best, face = t, wp.vec3(0.0, 0.0, nz)
    mid, half = _chord(rel, direction, radius)
    if half >= 0.0:
        for side in range(2):
            t = mid + float(2 * side - 1) * half
            z = o[2] + t * d[2]
            if t > 0.0 and t < best and (not cylinder or (z >= 0.0 and z <= 2.0 * center[2])):
                best, face = t, wp.normalize(rel + direction * t)
    return best, face


@wp.func
def _capsule_hit(o: wp.vec3, d: wp.vec3, center: wp.vec3, extents: wp.vec3,
                 k: int, best: float, face: wp.vec3):
    # Intersect the finite shaft and both outward hemispheres. The AABB
    # includes the rounded caps, so subtract one radius from each end.
    radius = wp.min(extents[0], wp.min(extents[1], extents[2]))
    half_length = extents[k] - radius
    axis = wp.vec3(0.0)
    axis[k] = 1.0
    delta = o - center
    for part in range(3):
        rel = delta - axis * (float(part - 1) * half_length)
        direction = d
        if part == 1:
            rel = delta - axis * delta[k]
            direction = d - axis * d[k]
        mid, half = _chord(rel, direction, radius)
        if half >= 0.0:
            for side in range(2):
                t = mid + float(2 * side - 1) * half
                axial = delta[k] + t * d[k]
                valid = ((part == 0 and axial <= -half_length)
                         or (part == 1 and wp.abs(axial) <= half_length)
                         or (part == 2 and axial >= half_length))
                if t > 0.0 and t < best and valid:
                    best, face = t, wp.normalize(rel + direction * t)
    return best, face


@wp.kernel(enable_backward=False)
def _trace(origin: wp.array[wp.vec3], optical: wp.array[wp.mat33], lanes: wp.array[wp.int64],
           bvh: wp.uint64, toys: wp.array3d[float], z: wp.array3d[float],
           normals: wp.array4d[float], rho: wp.array3d[float]):
    b, row, col = wp.tid()
    u = ((float(col) + 0.5) * (2.0 / float(_RAW_W)) - 1.0) * _X
    v = ((float(row) + 0.5) * (2.0 / float(_RAW_H)) - 1.0) * _Y
    o, r = origin[b], optical[b]
    d = r * wp.vec3(1.0, -u, -v)  # Ray parameter is optical Z, not radial range.
    best, face, hit = float(_FAR), wp.vec3(0.0), int(-2)
    if d[2] < 0.0:
        t = -o[2] / d[2]
        # Match the 5 x 3 m plane half-extents in Toy course.scene_xml for rays.
        p = o + d * t
        if t > 0.0 and t < best and wp.abs(p[0]) <= 5.0 and wp.abs(p[1]) <= 3.0:
            best, face, hit = t, wp.vec3(0.0, 0.0, 1.0), -1
    if bvh != wp.uint64(0):
        query = wp.bvh_query_ray(bvh, o, d)
        i = int(0)
        while wp.bvh_query_next(query, i):
            kind = int(toys[0, i, 5])
            if kind == 0:
                inv = wp.vec3(0.0)
                for k in range(3):
                    inv[k] = 1.0 / d[k] if wp.abs(d[k]) >= 1.0e-9 else 1.0e9
                best, face, hit = lab_rays._box_hit(toys, 0, i, o, inv, 0.0, best, face, hit)
            else:
                center = wp.vec3(toys[0, i, 0], toys[0, i, 1], 0.5 * toys[0, i, 4])
                if kind >= 3:
                    extents = wp.vec3(toys[0, i, 2], toys[0, i, 3], center[2])
                    t, normal = _capsule_hit(o, d, center, extents, kind - 3, best, face)
                else:
                    t, normal = _round_hit(o, d, center, toys[0, i, 2], kind == 1, best, face)
                if t < best:
                    best, face, hit = t, normal, i

    # Too-close foreground occludes the background even without a valid return.
    if best < _NEAR:
        best, face, hit = float(_FAR), wp.vec3(0.0), -2
    local = wp.transpose(r) * face
    z[b, row, col] = best
    normals[b, 0, row, col] = -local[1]
    normals[b, 1, row, col] = -local[2]
    normals[b, 2, row, col] = local[0]
    # Same synthetic near-IR reflectance proxy as the FMN Lab toy task.
    albedo = 0.55 if hit == -1 else 0.0
    if hit >= 0:
        albedo = 0.12 + 0.8 * float((hit * 37 + int(lanes[b]) * 13 + 19) % 101) / 100.0
    rho[b, row, col] = albedo


class ToyCamera:
    def __init__(self, toys, count, device, seed, vision_dr="v25"):
        if vision_dr not in ("v25", "off"):
            raise ValueError("Expected v25 or off for camera randomization")
        wp.init()
        self.device = torch.device(device)
        self._external_streams = {}
        self.visual = lab_tof.ActiveToF(count, seed, device, enhanced=True) if vision_dr == "v25" else None
        self.ticks = np.full(count, -1, np.int64)
        self.fresh_ids = []
        self.image = torch.full((count, depth.HEIGHT, depth.WIDTH), depth.FAR, device=device)
        self.poses = torch.empty((count, vision.max_latency("v25") + 1, 12), device=device)
        self.mount, self.pitch = depth.camera_pose("tof_v25")
        # Each Toy geom is centered at (x,y,h/2), with base z=0.
        kinds = {"box": 0, "cylinder": 1, "sphere": 2, "capsule_x": 3, "capsule_y": 4, "capsule_z": 5}
        rows = [[t.x, t.y, t.a, t.b, t.h, kinds[t.kind]] for t in toys]
        self.layout = torch.tensor(rows or [[0.] * 6], dtype=torch.float32, device=device)[None]
        self.bvh = None
        if rows:
            bounds = np.array(rows, dtype=np.float32)
            x, y, a, b, h, _ = bounds.T
            lower = np.stack((x - a, y - b, np.zeros_like(h)), -1)
            upper = np.stack((x + a, y + b, h), -1)
            stream = self._stream()
            with wp.ScopedStream(stream) if stream is not None else nullcontext():
                self.bvh = wp.Bvh(wp.array(lower, dtype=wp.vec3, device=str(device)),
                                  wp.array(upper, dtype=wp.vec3, device=str(device)))

    def _stream(self):
        if self.device.type != "cuda":
            return None
        current = torch.cuda.current_stream(self.device)
        bound = wp.get_stream(str(current.device))
        # distill.main owns this registration across camera and map lifetimes.
        # In Warp 1.20.1 a second wrapper's destructor unregisters the same
        # native handle, breaking the next ToyPhysics.capture().
        if (bound.cuda_stream or 0) == current.cuda_stream:
            return bound
        # Standalone renderers may select a Torch stream without binding Warp.
        # Retain their wrappers and still follow changes of the current stream.
        if current not in self._external_streams:
            self._external_streams[current] = wp.stream_from_torch(current)
        return self._external_streams[current]

    def _render(self, origin, optical, ids):
        z = origin.new_empty((len(ids), depth.V25_HEIGHT, depth.V25_WIDTH))
        normals = origin.new_empty((len(ids), 3, *z.shape[1:]))
        rho = torch.empty_like(z)
        wp.launch(_trace, dim=z.shape, device=str(self.device), stream=self._stream(),
                  inputs=[wp.from_torch(origin.contiguous(), dtype=wp.vec3),
                          wp.from_torch(optical.contiguous(), dtype=wp.mat33),
                          wp.from_torch(ids), self.bvh.id if self.bvh else 0, wp.from_torch(self.layout)],
                  outputs=[wp.from_torch(t) for t in (z, normals, rho)])
        return z, normals, rho

    @torch.no_grad()
    def capture(self, p, R, v, reset, control_steps):
        """Observe a BASELINK pose before acting. Each reset lane starts a new clock."""
        if isinstance(reset, torch.Tensor):
            reset = reset.detach().cpu().numpy()
        reset = np.asarray(reset, dtype=bool)
        if reset.shape != self.ticks.shape:
            raise ValueError("Expected one reset flag per environment")
        reset = reset | (self.ticks < 0)
        current = torch.cat((p, R.flatten(1)), 1)
        self.poses = torch.cat((current[:, None], self.poses[:, :-1]), 1)
        if reset.any():
            self.ticks[reset] = 0
            ids = torch.as_tensor(np.flatnonzero(reset), device=self.device)
            self.poses[ids] = current[ids, None]
            dr = self.visual.reset(reset, control_steps) if self.visual else None
            optical = depth.rotation(np, dr["roll"] if dr else 0.,
                                     self.pitch + (dr["pitch"] if dr else 0.), dr["yaw"] if dr else 0.)
            mount = self.mount + dr["mount"] if dr else self.mount
            self.offset = torch.as_tensor(mount, dtype=p.dtype, device=self.device).expand(len(p), 3)
            self.optical = torch.as_tensor(optical, dtype=p.dtype, device=self.device).expand(len(p), 3, 3)
        fresh = self.ticks % lab_tof._TICKS == 0
        self.fresh_ids = np.flatnonzero(fresh).tolist()
        self.ticks += 1
        if self.fresh_ids:
            # Previous frames may be referenced by the learner's rollout.
            self.image = self.image.clone()
            due = torch.as_tensor(self.fresh_ids, device=self.device)
            for ix in due.split(lab_tof._RAW_CHUNK):
                delay = self.visual.latency(ix) if self.visual else 0
                pose = self.poses[ix, delay]
                rotation = pose[:, 3:].view(-1, 3, 3)
                origin = pose[:, :3] + (rotation @ self.offset[ix, :, None]).squeeze(-1)
                z, normals, rho = self._render(origin, rotation @ self.optical[ix], ix)
                image = (self.visual.capture(z, ix, normals=normals, reflectance=rho,
                                             speed=v[ix, :2].norm(dim=-1))
                         if self.visual else lab_tof.reduce_depth(z))
                self.image.index_copy_(0, ix, image)
        return self.image, torch.as_tensor(fresh, device=self.device)
