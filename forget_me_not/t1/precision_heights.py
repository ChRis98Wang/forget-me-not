"""Camera-independent privileged toy-map labels for the periodic walking field."""
import torch

from .precision_terrain import CELL, CELLS, PARTS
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
