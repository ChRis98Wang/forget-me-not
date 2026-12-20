"""T1 head depth for the policy. Output is optical Z in metres, float32 H×W.

The legacy translation is from shoumen/runs/calibration/head_camera.json
with 25° downward pitch for locomotion. The tof_main preset approximates
the centre and outward normal of the T1-V2 front window in baselink.STL.
Both use the same 87°×58° rectified pinhole. The tof_v25 preset uses
the front window pose with a fixed 112°×82° pinhole on a 288×190 grid.
All use 0.25–6 m optical Z. The mount is an estimate, not a calibration.
"""

from functools import lru_cache
import math

import numpy as np


HEIGHT, WIDTH = 42, 72
NEAR, FAR = 0.25, 6.0
MOUNT = (0.2306492334, 0.0009002243, 0.0833819215)
PITCH_DEG = 25.0
_FRONT = ((.286, 0., -.014), 7.5)
CAMERAS = {
    "legacy": (MOUNT, PITCH_DEG),
    "tof_main": _FRONT,
    "tof_v25": _FRONT,
}
_X = math.tan(math.radians(87 / 2))
_Y = math.tan(math.radians(58 / 2))
_U, _V = np.meshgrid(
    ((np.arange(WIDTH) + 0.5) * (2 / WIDTH) - 1) * _X,
    ((np.arange(HEIGHT) + 0.5) * (2 / HEIGHT) - 1) * _Y,
)
V25_HEIGHT, V25_WIDTH = 190, 288
V25_HFOV, V25_VFOV = 112., 82.
# Nearest raw pixel at each output pixel centre. On a tie choose the higher
# index. These samples define both the hardware crop and the simulated rays.
V25_ROWS = ((np.arange(HEIGHT) + .5) * V25_HEIGHT / HEIGHT).astype(np.intp)
V25_COLS = ((np.arange(WIDTH) + .5) * V25_WIDTH / WIDTH).astype(np.intp)
_V25_U, _V25_V = np.meshgrid(
    ((V25_COLS + .5) * (2 / V25_WIDTH) - 1) * math.tan(math.radians(V25_HFOV / 2)),
    ((V25_ROWS + .5) * (2 / V25_HEIGHT) - 1) * math.tan(math.radians(V25_VFOV / 2)),
)
_TERRAIN = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)


def camera_pose(camera="legacy", mount=None, pitch_deg=None):
    """Resolve BASELINK translation in metres and positive-down pitch in degrees."""
    if camera not in CAMERAS:
        raise ValueError(f"Unknown camera {camera!r}. Choose from {tuple(CAMERAS)}")
    xyz, pitch = CAMERAS[camera]
    xyz = np.asarray(xyz if mount is None else mount)
    pitch = np.asarray(pitch if pitch_deg is None else pitch_deg)
    if xyz.shape != (3,) or xyz.dtype.kind not in "iuf" or not ((xyz >= -1) & (xyz <= 1)).all():
        raise ValueError("Expected a BASELINK camera mount [x, y, z] in metres, within ±1 m")
    if pitch.ndim or pitch.dtype.kind not in "iuf" or not -90 <= pitch <= 90:
        raise ValueError("Expected camera pitch from -90 to 90 degrees")
    return tuple(map(float, xyz)), float(pitch)


def add_camera_args(parser):
    parser.add_argument("--camera", choices=tuple(CAMERAS),
                        help="Front window presets: tof_main (87×58 deg) and tof_v25 (112×82 deg, 288×190)")
    parser.add_argument("--mount", type=float, nargs=3, metavar=("X", "Y", "Z"),
                        help="Camera position in BASELINK metres, forward/left/up")
    parser.add_argument("--pitch-deg", type=float, help="Camera pitch relative to BASELINK, positive down")


def apply_camera_args(config, args):
    """Keep checkpoint settings unless explicitly switching presets or overriding fields."""
    previous = config.get("camera", "legacy")
    camera = args.camera
    if (getattr(args, "vision_dr", None) or config.get("vision_dr")) == "v25":
        if camera not in (None, "tof_v25"):
            raise ValueError("--vision-dr v25 requires --camera tof_v25")
        camera = "tof_v25"
    config["camera"] = camera or previous
    if config["camera"] != previous and not (previous == "tof_main" and camera == "tof_v25"):
        config.update(mount=None, pitch_deg=None)
    if args.mount is not None:
        config["mount"] = args.mount
    if args.pitch_deg is not None:
        config["pitch_deg"] = args.pitch_deg
    # Record resolved numbers so runs remain reproducible if a preset changes.
    xyz, pitch = camera_pose(config["camera"], config.get("mount"), config.get("pitch_deg"))
    config.update(mount=list(xyz), pitch_deg=pitch)


def _depth(z):
    # A missing observation is never encoded as a very close obstacle.
    return np.clip(np.where(np.isfinite(z) & (z > 0), z, FAR), NEAR, FAR).astype(np.float32)


def rotation(xp, roll_deg, pitch_deg, yaw_deg):
    """Broadcast Rz(yaw) @ Ry(pitch) @ Rx(roll) in forward/left/up coordinates."""
    r, p, y = xp.broadcast_arrays(*(xp.deg2rad(x) for x in (roll_deg, pitch_deg, yaw_deg)))
    cr, sr = xp.cos(r), xp.sin(r)
    cp, sp = xp.cos(p), xp.sin(p)
    cy, sy = xp.cos(y), xp.sin(y)
    return xp.stack((
        xp.stack((cy*cp, cy*sp*sr - sy*cr, cy*sp*cr + sy*sr), axis=-1),
        xp.stack((sy*cp, sy*sp*sr + cy*cr, sy*sp*cr - cy*sr), axis=-1),
        xp.stack((-sp, cp*sr, cp*cr), axis=-1),
    ), axis=-2)


@lru_cache(maxsize=16)
def _rays(pitch_deg, camera="legacy", raw=False):
    # Camera (right, down, forward) -> BASELINK (forward, left, up).
    if camera not in CAMERAS:
        raise ValueError(f"Unknown camera {camera!r}")
    if raw:
        if camera != "tof_v25":
            raise ValueError("Full-grid ray casting requires tof_v25")
        u, v = np.meshgrid(
            ((np.arange(V25_WIDTH) + .5) * (2 / V25_WIDTH) - 1) * math.tan(math.radians(V25_HFOV / 2)),
            ((np.arange(V25_HEIGHT) + .5) * (2 / V25_HEIGHT) - 1) * math.tan(math.radians(V25_VFOV / 2)),
        )
    else:
        u, v = (_V25_U, _V25_V) if camera == "tof_v25" else (_U, _V)
    a = math.radians(pitch_deg)
    c, s = math.cos(a), math.sin(a)
    rays = np.stack((c - s * v, -u, -s - c * v), axis=-1).reshape(-1, 3)
    lengths = np.linalg.norm(rays, axis=1)
    return rays / lengths[:, None], lengths


def render(model, data, *, pitch_deg=None, mount=None, pose=None, camera="legacy", roll_deg=0., yaw_deg=0.,
           raw=False, reflectance=None):
    """Raycast visible terrain after mj_forward; robot geoms belong to group 1.

    The first surface hit in group 0 occludes all surfaces behind it. Keep
    the full BASELINK rotation, including pitch and roll at exposure time.
    For delayed captures on static terrain, pose is the historical BASELINK
    (position, rotation matrix) in world coordinates. raw=True casts the full
    V25 pixel grid for pre-reduction corruption and small-obstacle evaluation.
    Supplying per-geom reflectance additionally returns right/down/forward unit
    normals (3,H,W) and the hit material proxy (H,W), for simulation only.
    """
    import mujoco  # Keep preprocessing and online inference independent of the simulator.

    # The environment validates the nominal pose before adding per-episode drift.
    # A perturbed mount can be just outside the nominal configuration limits.
    if mount is None or pitch_deg is None:
        xyz_default, pitch_default = camera_pose(camera)
        mount = xyz_default if mount is None else mount
        pitch_deg = pitch_default if pitch_deg is None else pitch_deg
    if not all(map(math.isfinite, (roll_deg, pitch_deg, yaw_deg))):
        raise ValueError("Expected finite camera angles in degrees")
    base = data.body("BASELINK")
    xyz, body = (base.xpos, base.xmat.reshape(3, 3)) if pose is None else pose
    origin = xyz + body @ mount
    if roll_deg or yaw_deg or reflectance is not None:
        directions, lengths = _rays(0., camera, raw)
        body = body @ rotation(np, roll_deg, pitch_deg, yaw_deg)
    else:
        directions, lengths = _rays(pitch_deg, camera, raw)
    n = len(directions)
    distance = np.empty(n)
    geom = np.empty(n, dtype=np.int32)
    normal = np.zeros(3*n) if reflectance is not None else None
    mujoco.mj_multiRay(
        model, data, origin, (directions @ body.T).ravel(), _TERRAIN, 1, base.id,
        geom, distance, normal, n, FAR * lengths.max(),
    )
    shape = (V25_HEIGHT, V25_WIDTH) if raw else (HEIGHT, WIDTH)
    z = _depth((distance / lengths).reshape(shape))
    if normal is None:
        return z
    # body includes the optical rotation but still uses forward/left/up axes.
    local = normal.reshape(n, 3) @ body
    optical = np.stack((-local[:, 1], -local[:, 2], local[:, 0])).astype(np.float32)
    optical[:, geom < 0] = 0.
    signal = np.where(geom >= 0, reflectance[geom], 0.)
    return z, optical.reshape(3, *shape), signal.reshape(shape)


def preprocess_tof(raw, *, scale=1.0, radial=False, intrinsics=None, camera="legacy"):
    """Sample a rectified H×W depth frame at the same rays used by render().

    tof_v25 takes a (190, 288) optical Z frame in metres at 112°×82°.
    For legacy and tof_main, use scale=0.001 for millimetres.
    Pass raw (fx, fy, cx, cy) in pixel-centre coordinates when calibrated.
    If omitted, assume the full nominal FOV and centred principal point.
    Set radial=True for Euclidean range instead of axial depth. Non-positive,
    non-finite or out-of-frame returns become FAR. Clip positive returns to
    [NEAR, FAR]. Replace device-specific invalid sentinels with zero first.
    """
    raw = np.asarray(raw)
    if camera not in CAMERAS:
        raise ValueError(f"Unknown camera {camera!r}")
    if camera == "tof_v25":
        if raw.shape != (V25_HEIGHT, V25_WIDTH) or scale != 1.0 or radial or intrinsics is not None:
            raise ValueError("tof_v25 requires (190, 288) optical Z in metres with fixed intrinsics")
        return _depth(raw[V25_ROWS[:, None], V25_COLS])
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
