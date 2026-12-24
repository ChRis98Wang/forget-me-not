"""Camera-independent privileged toy-map labels for the periodic walking field."""
import torch

from .precision_terrain import CELL, CELLS, PARTS, SLOTS
from .precision_walk import extents
from .toy_map import X_EDGES, Y_EDGES

try:
    import warp as wp
except ModuleNotFoundError:
    wp = None


if wp is not None:
    # Match the separate float32 operations in toy_map.toy_heights, especially
    # its strict inequalities at the cell edges.
    wp.set_module_options({"enable_backward": False, "fast_math": False, "fuse_fp": False})
    _Edges = wp.types.vector(length=10, dtype=wp.float32)
    _X = wp.constant(_Edges(*X_EDGES))
    _Y = wp.constant(_Edges(*Y_EDGES))
    _CELL = wp.constant(CELL)
    _N = wp.constant(CELLS)
    _PARTS = wp.constant(PARTS)

    @wp.kernel(enable_backward=False)
    def _foot_clearance(points: wp.array3d[float], rx: wp.array2d[float], ry: wp.array2d[float],
                        layout: wp.array3d[float], ids: wp.array[wp.int64], out: wp.array2d[float]):
        b, i = wp.tid()
        lane = ids[b]
        if lane < wp.int64(0) or lane >= wp.int64(layout.shape[0]):
            return
        world = int(lane)
        x, y = points[b, i, 0], points[b, i, 1]
        hx, hy = rx[b, i // 49], ry[b, i // 49]
        if not (wp.isfinite(x) and wp.isfinite(y)):
            out[world, i] = wp.NAN
            return
        # Each solid is entirely inside its 65 cm cell. Only cells touching
        # the footprint plus the 6 cm clamp can affect the minimum. An extra
        # millimetre protects the bounds at rounded periodic seams.
        ex, ey = hx + 0.061, hy + 0.061
        lo_x, hi_x = int(wp.floor((x-ex)/_CELL)), int(wp.floor((x+ex)/_CELL))
        lo_y, hi_y = int(wp.floor((y-ey)/_CELL)), int(wp.floor((y+ey)/_CELL))
        gap = float(0.06)
        for ix in range(lo_x, hi_x+1):
            for iy in range(lo_y, hi_y+1):
                # Field.refresh indexes the physical window by signed world
                # cell modulo three. The boxes have already been unwrapped.
                cell = ((ix % 3 + 3) % 3)*3 + (iy % 3 + 3) % 3
                start = cell*_PARTS
                for k in range(start, start+_PARTS):
                    if layout[world, k, 4] > 0.0:
                        dx = wp.abs(x - layout[world, k, 0]) - layout[world, k, 2] - hx
                        dy = wp.abs(y - layout[world, k, 1]) - layout[world, k, 3] - hy
                        gap = wp.min(gap, wp.max(dx, dy))
        out[world, i] = wp.max(gap, -0.06)

    @wp.kernel(enable_backward=False)
    def _dynamic_gap(points: wp.array3d[float], half: wp.array3d[float],
                     maps: wp.array4d[float], ids: wp.array[wp.int64], out: wp.array2d[float]):
        # A fast approach can put a candidate outside the current collision
        # window. Read the full periodic field rather than clipping its label.
        b, i = wp.tid()
        lane = int(ids[b])
        x, y = points[b, i, 0], points[b, i, 1]
        hx, hy = half[b, i, 0], half[b, i, 1]
        if not (wp.isfinite(x) and wp.isfinite(y) and wp.isfinite(hx) and wp.isfinite(hy)):
            out[b, i] = wp.NAN
            return
        gap = float(0.06)
        for ix in range(int(wp.floor((x-hx-.061)/_CELL)), int(wp.floor((x+hx+.061)/_CELL))+1):
            wx = ((ix % _N) + _N) % _N
            px = x - float(ix-wx)*_CELL
            for iy in range(int(wp.floor((y-hy-.061)/_CELL)), int(wp.floor((y+hy+.061)/_CELL))+1):
                wy = ((iy % _N) + _N) % _N
                py = y - float(iy-wy)*_CELL
                cell = wx*_N + wy
                for k in range(_PARTS):
                    if maps[lane, cell, k, 4] > 0.:
                        dx = wp.abs(px-maps[lane, cell, k, 0]) - maps[lane, cell, k, 2] - hx
                        dy = wp.abs(py-maps[lane, cell, k, 1]) - maps[lane, cell, k, 3] - hy
                        gap = wp.min(gap, wp.max(dx, dy))
        out[b, i] = wp.max(gap, -0.06)

    @wp.kernel(enable_backward=False)
    def _heights(xyz: wp.array2d[float], cosines: wp.array[float], sines: wp.array[float],
                 maps: wp.array4d[float], out: wp.array2d[float]):
        b, i, j = wp.tid()
        c, s = cosines[b], sines[b]
        abs_c, abs_s = wp.abs(c), wp.abs(s)
        x0, x1, y0, y1 = _X[i], _X[i+1], _Y[j], _Y[j+1]
        u, v = (x0+x1)*0.5, (y0+y1)*0.5
        a, d = (x1-x0)*0.5, (y1-y0)*0.5
        bx, by = xyz[b, 0], xyz[b, 1]
        cx, cy = bx + c*u - s*v, by + s*u + c*v

        # The target tests a projected AABB, so conservatively project *its*
        # extent back into world axes too. With max half-size 49 mm this costs
        # at most 49 mm * (abs(c) + abs(s))^2 <= 98 mm along either axis.
        ex, ey = abs_c*a + abs_s*d + 0.10, abs_s*a + abs_c*d + 0.10
        lo_x, hi_x = int(wp.floor((cx-ex)/_CELL)), int(wp.floor((cx+ex)/_CELL))
        lo_y, hi_y = int(wp.floor((cy-ey)/_CELL)), int(wp.floor((cy+ey)/_CELL))
        height = float(0.)
        for ix in range(lo_x, hi_x+1):
            wx = ((ix % _N) + _N) % _N
            sx = float(ix-wx)*_CELL
            for iy in range(lo_y, hi_y+1):
                wy = ((iy % _N) + _N) % _N
                sy = float(iy-wy)*_CELL
                cell = wx*_N + wy
                for k in range(maps.shape[2]):
                    z = maps[b, cell, k, 4]
                    if z > height:
                        dx = maps[b, cell, k, 0] + sx - bx
                        dy = maps[b, cell, k, 1] + sy - by
                        hx, hy = maps[b, cell, k, 2], maps[b, cell, k, 3]
                        x, y = dx*c + dy*s, dy*c - dx*s
                        rx, ry = abs_c*hx + abs_s*hy, abs_s*hx + abs_c*hy
                        if x+rx > x0 and x-rx < x1 and y+ry > y0 and y-ry < y1:
                            height = z
        out[b, i*9+j] = height


def heights(xyz, yaw, maps):
    """Return [world, 81] float32 top heights on the caller's Torch stream.

    Input is Field.maps, a single periodic copy grouped by world cells. Only
    the output and a pair of heading vectors are allocated per control tick.
    """
    if wp is None:
        raise ImportError("Precision map acceleration requires warp-lang")
    n, device = len(xyz), xyz.device
    if xyz.shape != (n, 3) or yaw.shape != (n,) or maps.shape != (n, CELLS**2, PARTS, 5):
        raise ValueError("Expected [N,3] poses, [N] headings and an unflattened Field.maps")
    if any(x.dtype != torch.float32 or x.device != device for x in (xyz, yaw, maps)):
        raise TypeError("Use float32 geometry on a single device")
    out = xyz.new_empty((n, 81))
    if n:
        wp.init()
        stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if xyz.is_cuda else None
        # Match Torch's trig functions for poses that land exactly on a boundary.
        wp.launch(_heights, dim=(n, 9, 9), device=str(device), stream=stream,
                  inputs=[wp.from_torch(x) for x in (xyz, yaw.cos(), yaw.sin(), maps)],
                  outputs=[wp.from_torch(out)])
    return out


def foot_clearance(task, xyz, yaw, layout, ids, previous=None):
    """Compute the 196 auxiliary labels for new frames in a Field.refresh layout.

    A partial reset keeps other labels from the same tick. Never alter a
    previous observation held by PPO. IDs are unique, as scheduled by LabEnv.
    """
    if wp is None:
        raise ImportError("Precision map acceleration requires warp-lang")
    n, device = len(xyz), xyz.device
    if (xyz.shape != (n, 3) or yaw.shape != (n,) or layout.shape != (n, SLOTS, 5)
            or ids.ndim != 1 or task.candidates.shape != (196, 2)
            or task.half_x.shape != (4,) or task.half_y.shape != (4,)
            or (previous is not None and previous.shape != (n, 196))):
        raise ValueError("Expected T1 poses, a 3x3 collision window, and a 4x7x7 candidate grid")
    out = xyz.new_zeros((n, 196)) if previous is None else previous.clone()
    if (ids.device != device or ids.dtype != torch.long or
            any(t.dtype != torch.float32 or t.device != device for t in (xyz, yaw, layout, out))):
        raise TypeError("Use float32 geometry and int64 lane IDs on one device")
    if len(ids):
        # Match the Torch reference for rotations, including matmul precision.
        angle = yaw[ids]
        c, s = angle.cos(), angle.sin()
        basis = torch.stack((c, s, -s, c), -1).view(-1, 2, 2)
        points = task.candidates @ basis + xyz[ids, None, :2]
        rx, ry = extents(task, angle)
        wp.init()
        stream = wp.stream_from_torch(torch.cuda.current_stream(device)) if xyz.is_cuda else None
        wp.launch(_foot_clearance, dim=(len(ids), 196), device=str(device), stream=stream,
                  inputs=[wp.from_torch(t) for t in (points, rx, ry, layout, ids)],
                  outputs=[wp.from_torch(out)])
    return out


def dynamic_clearance(task, pose, maps, ids, centres, path, turn_rate):
    """Label 196 static placements and 2 x 7 hypothetical swept wheel corridors."""
    from .dynamic_footholds import wheel_tracks
    yaw = pose[:, 3]
    c, s = yaw.cos(), yaw.sin()
    basis = torch.stack((c, s, -s, c), -1).view(-1, 2, 2)
    grid = centres[:, :, None] + task.query_offsets
    placements = grid.flatten(1, 2) @ basis
    rx, ry = extents(task, yaw)
    radii = torch.stack((rx, ry), -1).repeat_interleave(49, 1)

    # Enclose each 50 ms segment, including motion between endpoints.
    # Bound the change of projected half-extents by radius * yaw excursion.
    track = (wheel_tracks(path).flatten(1, 3) @ basis).view(-1, 14, 5, 2)
    mids = .5*(track[:, :, 1:] + track[:, :, :-1])
    travel = .5*(track[:, :, 1:] - track[:, :, :-1]).abs()
    times = torch.arange(4, device=pose.device)*.05 + .025
    angle = yaw[:, None] + turn_rate[:, None]*times
    co, sn = angle.cos().abs(), angle.sin().abs()
    wheel = torch.stack((.070*co+.015*sn, .070*sn+.015*co), -1)
    wheel = wheel + .072*.025*turn_rate.abs()[:, None, None]
    intervals = travel + wheel[:, None]
    points = torch.cat((placements, mids.flatten(1, 2)), 1) + pose[:, None, :2]
    half = torch.cat((radii, intervals.flatten(1, 2)), 1)
    out = pose.new_empty(points.shape[:2])
    stream = wp.stream_from_torch(torch.cuda.current_stream(pose.device)) if pose.is_cuda else None
    wp.launch(_dynamic_gap, dim=out.shape, device=str(pose.device), stream=stream,
              inputs=[wp.from_torch(t) for t in (points, half, maps, ids)],
              outputs=[wp.from_torch(out)])
    return out[:, :196], out[:, 196:].reshape(-1, 14, 4).amin(-1)
