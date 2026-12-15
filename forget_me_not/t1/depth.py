"""T1 head depth for the policy. Output is optical Z in metres, float32 H×W.

The translation is from shoumen/runs/calibration/head_camera.json. The
87°×58° rectified pinhole and 0.25–6 m operating interval follow that
project's depth simulation. A downward pitch of 25° is a locomotion
assumption. None of these defaults certify a physical ToF installation.
"""

from functools import lru_cache
import math

import numpy as np


HEIGHT, WIDTH = 42, 72
NEAR, FAR = 0.25, 6.0
MOUNT = (0.2306492334, 0.0009002243, 0.0833819215)
PITCH_DEG = 25.0
_X = math.tan(math.radians(87 / 2))
_Y = math.tan(math.radians(58 / 2))
_U, _V = np.meshgrid(
    ((np.arange(WIDTH) + 0.5) * (2 / WIDTH) - 1) * _X,
    ((np.arange(HEIGHT) + 0.5) * (2 / HEIGHT) - 1) * _Y,
)
_TERRAIN = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)


def _depth(z):
    # A missing observation is never encoded as a very close obstacle.
    return np.clip(np.where(np.isfinite(z) & (z > 0), z, FAR), NEAR, FAR).astype(np.float32)


@lru_cache(maxsize=16)
def _rays(pitch_deg):
    # Camera (right, down, forward) -> BASELINK (forward, left, up).
    a = math.radians(pitch_deg)
    c, s = math.cos(a), math.sin(a)
    rays = np.stack((c - s * _V, -_U, -s - c * _V), axis=-1).reshape(-1, 3)
    lengths = np.linalg.norm(rays, axis=1)
    return rays / lengths[:, None], lengths


def render(model, data, *, pitch_deg=PITCH_DEG, mount=MOUNT):
    """Raycast visible terrain after mj_forward; robot geoms belong to group 1.

    The first surface hit in group 0 occludes all surfaces behind it. Keep
    the full BASELINK rotation, including pitch and roll at exposure time.
    """
    import mujoco  # Keep preprocessing and online inference independent of the simulator.

    base = data.body("BASELINK")
    rotation = base.xmat.reshape(3, 3)
    origin = base.xpos + rotation @ mount
    directions, lengths = _rays(pitch_deg)
    n = len(directions)
    distance = np.empty(n)
    mujoco.mj_multiRay(
        model, data, origin, (directions @ rotation.T).ravel(), _TERRAIN, 1, base.id,
        np.empty(n, dtype=np.int32), distance, None, n, FAR * lengths.max(),
    )
    return _depth((distance / lengths).reshape(HEIGHT, WIDTH))


def preprocess_tof(raw, *, scale=1.0, radial=False, intrinsics=None):
    """Sample a rectified H×W depth frame at the same rays used by render().

    A 288×190 frame arrives as (190, 288). Use scale=0.001 for millimetres.
    Pass raw (fx, fy, cx, cy) in pixel-centre coordinates when calibrated.
    If omitted, assume the full nominal FOV and centred principal point.
    Set radial=True for Euclidean range instead of axial depth. Non-positive,
    non-finite or out-of-frame returns become FAR. Clip positive returns to
    [NEAR, FAR]. Replace device-specific invalid sentinels with zero first.
    """
    raw = np.asarray(raw)
    if raw.ndim != 2 or not raw.size:
        raise ValueError("Expected a non-empty H×W depth frame")
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected positive metres per depth unit")
    h, w = raw.shape
    if intrinsics is None:
        intrinsics = (w / (2 * _X), h / (2 * _Y), (w - 1) / 2, (h - 1) / 2)
    fx, fy, cx, cy = intrinsics
    if not np.isfinite(intrinsics).all() or min(fx, fy) <= 0:
        raise ValueError("Expected finite camera intrinsics and positive focal lengths")
    # Nearest-neighbour sampling avoids blending the lip of a stone with the pit.
    u = np.floor(fx * _U + cx + 0.5).astype(np.intp)
    v = np.floor(fy * _V + cy + 0.5).astype(np.intp)
    valid = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    z = np.zeros_like(_U)
    z[valid] = raw[v[valid], u[valid]].astype(np.float64) * scale
    if radial:
        z /= np.sqrt(1 + ((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2)
    return _depth(z)
