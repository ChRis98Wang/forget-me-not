"""Read-only scene decorations and a metric depth dashboard for play-precision."""
from functools import lru_cache
import math

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .depth import FAR, NEAR, V25_HFOV
from .gait import LEGS
from .precision_walk import RADIUS


INK, SUB, MINT, GOLD = "#ecf6fc", "#9db8c8", "#57e7ce", "#ffcc77"
W, H = 896, 672
OFFSET = 52


def frame_size(risk_panel, track_panel=False):
    """V7 adds a wheel corridor and moving grid column beside the risk maps."""
    return (1920 if track_panel else 1536 if risk_panel else 1280), 800


@lru_cache(maxsize=None)
def _font(size):
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default(size=size)


def _palette():
    knots = [NEAR, .52, 1., 2., 3.6, FAR]
    colors = np.array([[255, 205, 98], [240, 148, 67], [60, 194, 178],
                       [30, 126, 156], [39, 74, 111], [12, 33, 55]])
    z = np.arange(round(FAR * 1000) + 1) / 1000.
    return np.column_stack([np.interp(z, knots, ch) for ch in colors.T]).astype(np.uint8)


RGB = _palette()
RISK_RGB = np.stack([np.interp(np.arange(101), [0, 50, 100], channel)
                     for channel in ((31, 255, 252), (124, 204, 74), (164, 119, 72))], -1).astype(np.uint8)
# Lift shadows in the third-person preview only. Depth uses the metric LUT above.
SCENE_LUT = np.rint(255 * (np.arange(256) / 255.) ** .76).astype(np.uint8)


def _depth(image, z, at, size):
    mm = np.rint(z.clip(NEAR, FAR) * 1000).astype(int)
    image.paste(Image.fromarray(RGB[mm]).resize(size, Image.Resampling.NEAREST), at)


def _markers(scene, base, target, heading, tracks=None):
    """Append visual-only geoms after updating the scene, never the physics model."""
    def connect(a, b, width=.012, arrow=False, color=None):
        kind = mj.mjtGeom.mjGEOM_ARROW if arrow else mj.mjtGeom.mjGEOM_CAPSULE
        geom = scene.geoms[scene.ngeom]
        if color is None:
            color = [1., .88, .2, 1.] if arrow else [.07, 1., .76, 1.]
        mj.mjv_initGeom(geom, kind, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                        np.array(color, np.float32))
        mj.mjv_connector(geom, kind, width, np.array(a), np.array(b))
        geom.emission = .55
        scene.ngeom += 1

    angle = np.linspace(0, 2 * math.pi, 33)
    rim = target + RADIUS * np.column_stack([np.cos(angle), np.sin(angle)])
    for a, b in zip(rim, rim[1:]):
        connect([*a, .085], [*b, .085], .009)
    connect([*target, .085], [*target, .34], .009)
    tip = target + .23 * np.array([math.cos(heading), math.sin(heading)])
    connect([*target, .34], [*tip, .34], .018, arrow=True)
    delta = target - base
    distance = np.linalg.norm(delta)
    for offset in np.arange(.29, distance - RADIUS - .06, .12):
        a = base + delta * offset / distance
        b = base + delta * (offset + .055) / distance
        connect([*a, .084], [*b, .084], .006)
    if tracks is not None:
        yaw = tracks["query_base_yaw_rad"]
        c, s = math.cos(yaw), math.sin(yaw)
        basis = np.array([[c, s], [-s, c]])
        origin = tracks["query_base_xy_m"]
        corners = .06 * np.array([[1, 1], [1, -1], [-1, -1], [-1, 1], [1, 1]])
        boxes = tracks["query_centres_xy_m"][:, None] + corners
        for box in boxes @ basis + origin:
            for a, b in zip(box, box[1:]):
                connect([*a, .014], [*b, .014], .003, color=[.32, .79, 1., 1.])
        for path in tracks["wheel_path_xy_m"] @ basis + origin:
            for a, b in zip(path, path[1:]):
                if np.linalg.norm(a-b) > 1.e-6:
                    connect([*a, .025], [*b, .025], .005, color=[1., .72, .24, 1.])


def _footholds(draw, scores):
    """The 7x7 windows are body aligned. Outline one best positive cell per leg."""
    draw.rounded_rectangle((19, 451, 211, 714), radius=8, fill="#102635")
    draw.text((30, 468), "Best foothold", fill=MINT, font=_font(15), anchor="lm")
    draw.text((144, 468), "2 cm", fill=SUB, font=_font(14), anchor="lm")
    draw.polygon([(193, 460), (188, 468), (198, 468)], fill=INK)
    draw.line((193, 467, 193, 475), fill=INK, width=2)
    # Positive X is up, positive Y is left. Keep unobserved cells distinct
    # from even weak support and risk. The value is not a probability.
    tiles = scores[:, ::-1, ::-1]
    unknown = "#2c4252"
    palette = np.array([[255, 125, 81], [154, 82, 63], [35, 115, 109], [87, 231, 206]])
    rgb = np.stack([np.interp(tiles, [-1., -1.e-8, 1.e-8, 1.], channel)
                    for channel in palette.T], -1).astype(np.uint8)
    for index, leg in enumerate(LEGS):
        x, y = 32 + 91*(index % 2), 501 + 98*(index // 2)
        peak = float(tiles[index].max())
        label = "--" if peak <= 0. else "<.01" if peak < .01 else f"{peak:.2f}"
        draw.text((x, y - 13), f"{leg}   {label}", font=_font(14), fill=INK, anchor="lm")
        for row, col in np.ndindex(7, 7):
            left, top = x + col*11, y + row*11
            color = tuple(rgb[index, row, col]) if tiles[index, row, col] else unknown
            draw.rectangle((left, top, left+9, top+9), fill=color)
        if peak > .25:
            # Break score ties toward the nominal anchor, never toward a corner.
            ties = np.argwhere(tiles[index] == peak)[::-1]
            row, col = ties[((ties-3)**2).sum(1).argmin()]
            left, top = x + col*11, y + row*11
            draw.rectangle((left-1, top-1, left+10, top+10), outline=INK, width=2)
    for x, title, color in ((29, "Risk", "#ff7d51"), (70, "Unknown", unknown), (141, "Support", MINT)):
        draw.rectangle((x, 691, x+7, 698), fill=color, outline=SUB if color == unknown else None)
        draw.text((x+11, 695), title, font=_font(12), fill=INK, anchor="lm")


def _risk_panel(draw, current, memory, contact, alpha=None):
    """V8 shows current overlap and clearance. Older actors compare overlap over time."""
    draw.line((1280, 52, 1280, 796), fill="#284354")

    def text(x, y, label, size=14, color=INK, anchor="lm"):
        draw.text((x, y), label, font=_font(size), fill=color, anchor=anchor)

    text(1296, 26, "03   Foothold risk", 19, MINT)
    text(1296, 62, "P(footprint overlap)" if alpha is None else f"V8 risk gate   {alpha:.1%}", 16)
    text(1465, 62, "2 cm", 15, SUB)
    draw.polygon([(1514, 54), (1509, 62), (1519, 62)], fill=INK)
    draw.line((1514, 61, 1514, 68), fill=INK, width=2)
    unknown = "#384956"
    draw.rectangle((1298, 81, 1310, 93), fill=unknown, outline=SUB)
    text(1317, 87, "No history" if alpha is None else "Unknown", 14, SUB)
    draw.rectangle((1419, 81, 1431, 93), outline=INK, width=2)
    text(1438, 87, "Center", 14, SUB)
    # Shared linear scale. A missing history entry is distinct from 0% risk.
    panels = ((105, "Current", current, 0), (390, "FMN history", memory, 0)) if alpha is None else (
        (105, "Overlap", current, 0), (390, "Gap < 1 cm", current, 1))
    for start, title, data, channel in panels:
        tiles = data[:, ::-1, ::-1, channel]
        known = (tiles >= 0.) & (tiles <= 1.)
        draw.rounded_rectangle((1296, start, 1520, start+272), radius=8, fill="#102635")
        text(1310, start+19, title, 16, MINT)
        text(1506, start+19, f"{known.sum()} / {known.size}", 14, SUB, "rm")
        for i, leg in enumerate(LEGS):
            x, y = 1310 + 111*(i % 2), start + 62 + 117*(i // 2)
            center = f"{tiles[i, 3, 3]:.1%}" if known[i, 3, 3] else "--"
            text(x, y-12, leg, 14, SUB)
            text(x+83, y-12, center, 14, INK, "rm")
            for row, col in np.ndindex(7, 7):
                left, top = x + col*12, y + row*12
                color = tuple(RISK_RGB[round(100.*float(tiles[i, row, col]))]) if known[i, row, col] else unknown
                draw.rectangle((left, top, left+10, top+10), fill=color)
            draw.rectangle((x+35, y+35, x+47, y+47), outline=INK, width=2)
    text(1297, 680, "0%", 14, SUB)
    for i, color in enumerate(RISK_RGB):
        x = 1325 + i*3//2
        draw.rectangle((x, 676, x+1, 684), fill=tuple(color))
    text(1520, 680, "100%", 14, SUB, "rm")
    # This is a per-limb future event, separate from footprint geometry.
    draw.rounded_rectangle((1296, 697, 1520, 792), radius=8, fill="#102635")
    text(1408, 713, "Toy contact   /   uncalibrated", 14, GOLD, "mm")
    from .collision_risk import COLLISION_METADATA
    from .gait import DT
    threshold = COLLISION_METADATA["contact_threshold_n"]
    horizon = COLLISION_METADATA["contact_horizon_ticks"]*DT*1000
    text(1408, 733, f"> {threshold:g} N   /   next {horizon:.0f} ms", 14, SUB, "mm")
    for i, leg in enumerate(LEGS):
        x = 1327 + 54*i
        text(x, 754, leg, 14, SUB, "mm")
        value = f"{contact[i]:.1%}" if 0. <= contact[i] <= 1. else "--"
        text(x, 775, value, 13, INK, "mm")


def _track_panel(draw, tracks, now, version="V7"):
    """All plan views are in the held query frame, with +Y on the left."""
    def text(x, y, label, size=14, color=INK, anchor="lm"):
        draw.text((x, y), label, font=_font(size), fill=color, anchor=anchor)

    draw.line((1536, 52, 1536, 796), fill="#284354")
    text(1552, 26, f"04   Motion preview   /   {version}", 19, MINT)
    text(1552, 62, "Dynamic grids", 16)
    age_ms = (now - tracks["query_time_s"])*1000
    text(1904, 62, f"Query age   {age_ms:.0f} ms", 14, SUB, "rm")
    centres, paths = tracks["query_centres_xy_m"], tracks["wheel_path_xy_m"]
    # Use a common metric scale, including during turns and high-speed commands.
    extent = max(.34, float(np.abs(centres).max()) + .07, float(np.abs(paths).max()) + .01)
    scale = 127 / extent

    def point(xy):
        return 1728 - float(xy[1])*scale, 223 - float(xy[0])*scale

    draw.rounded_rectangle((1552, 83, 1904, 366), radius=8, fill="#102635")
    draw.line((1565, 223, 1891, 223), fill="#284354")
    draw.line((1728, 95, 1728, 353), fill="#284354")
    draw.polygon([(1728, 211), (1720, 230), (1728, 227), (1736, 230)], fill=INK)
    blue = "#52caff"
    for i, centre in enumerate(centres):
        x, y = point(centre)
        r = .06*scale
        draw.rectangle((x-r, y-r, x+r, y+r), outline=blue, width=2)
        side = -1 if i % 2 == 0 else 1
        text(x+side*(r+16), y, LEGS[i], 13, INK, "mm")
    for path in paths:
        points = [point(pos) for pos in path]
        draw.line(points, fill=GOLD, width=3)
        for i, (x, y) in enumerate(points):
            r = 4 if i == 4 else 2
            draw.ellipse((x-r, y-r, x+r, y+r), fill=GOLD if i else INK)
    text(1554, 385, "12 cm grids", 14, blue)
    text(1902, 385, "Wheel paths   0–200 ms", 14, GOLD, "rm")
    text(1552, 420, "Wheel sweep risk   /   200 ms", 17, MINT)
    text(1552, 445, "P(clearance < 1 cm) by final offset", 15)
    text(1553, 474, "cm", 14, SUB)
    for col, cm in enumerate(range(6, -7, -2)):
        x = 1610 + col*45
        text(x, 474, f"{cm:+d}" if cm else "0", 14, SUB, "mm")
        for i, leg in enumerate(LEGS[2:]):
            y = 505 + i*37
            if col == 0:
                text(1555, y, leg)
            p = float(tracks["wheel_sweep_probability"][i, 6-col])
            rgb = tuple(RISK_RGB[round(p*100)]) if 0. <= p <= 1. else "#384956"
            draw.rectangle((x-21, y-16, x+21, y+16), fill=rgb, outline=INK if cm == 0 else None, width=2)
            value = f"{p:.0%}" if 0. <= p <= 1. else "--"
            text(x, y, value, 13, "#081824" if .17 <= p <= 1. else INK, "mm")
    text(1552, 582, "Left (+Y)", 14, SUB)
    text(1904, 582, "Right (−Y)", 14, SUB, "rm")
    text(1552, 621, "ToF evidence", 16, MINT)
    for x, title, color in ((1682, "Risk", "#ff7d51"), (1735, "Unknown", "#384956"), (1824, "Support", MINT)):
        draw.rectangle((x, 617, x+8, 625), fill=color, outline=SUB if color == "#384956" else None)
        text(x+13, 621, title, 13)
    for i, leg in enumerate(LEGS[2:]):
        y = 645 + i*59
        text(1555, y+23, leg)
        for col, tick in np.ndindex(7, 5):
            score = tracks["wheel_track_scores"][i, 6-col, tick]
            color = MINT if score > 0. else "#ff7d51" if score < 0. else "#384956"
            x, top = 1589 + col*45, y + tick*10
            draw.rectangle((x, top, x+42, top+7), fill=color)
    text(1552, 775, "Top to bottom   0, 50, 100, 150, 200 ms", 14, SUB)


class Canvas:
    def __init__(self, model, *, foothold_panel=False):
        # V5 uses a separate left column so the score grids never hide a foot.
        self.scene_x = 224 if foothold_panel else 0
        width = W - self.scene_x
        # Offscreen dimensions only. Clip planes, contacts and observations stay unchanged.
        model.vis.global_.offwidth = max(model.vis.global_.offwidth, width)
        model.vis.global_.offheight = max(model.vis.global_.offheight, H)
        self.renderer = mj.Renderer(model, width=width, height=H, max_geom=model.ngeom + 256)
        self.colors = {model.geom("floor").id: (.13, .19, .24),
                       model.geom("chassis_box").id: (.72, .86, .90),
                       model.geom("chassis_nose").id: (.72, .86, .90)}
        self.camera = mj.MjvCamera()
        mj.mjv_defaultFreeCamera(model, self.camera)
        self.camera.elevation = -42

    def close(self):
        self.renderer.close()

    def draw(self, env, args, trial, goal, heading, cmd, raw, policy, now, stamp, source, fresh, frozen,
             uwb_fix=None, relief=None, returning=None, footholds=None, risk=None, risk_memory=None, contact=None,
             tracks=None):
        base = env.data.qpos[:2]
        error = np.linalg.norm(goal - base)
        self.camera.azimuth = math.degrees(heading) + 55
        self.camera.distance = 1.55 + 1.12 * error
        self.camera.lookat[:] = [*(.57 * base + .43 * goal), .15]
        self.renderer.update_scene(env.data, camera=self.camera)
        scene = self.renderer.scene
        # Apply contrast only to the render scene, never to the sensor or terrain.
        if scene.nlight:
            scene.lights[0].ambient[:] = .42
            scene.lights[0].diffuse[:] = .84
        for i in range(scene.ngeom):
            geom = scene.geoms[i]
            if geom.objid in self.colors:
                geom.rgba[:3] = self.colors[geom.objid]
        _markers(scene, base, goal, heading, tracks)
        image = Image.new("RGB", frame_size(risk is not None, tracks is not None), "#0c1c2a")
        image.paste(Image.fromarray(SCENE_LUT[self.renderer.render()]), (self.scene_x, OFFSET))
        draw = ImageDraw.Draw(image)

        def text(x, y, message, color=INK, size=17):
            draw.text((x, y), message, fill=color, font=_font(size), anchor="lm")

        text(21, 26, "T1   /   PRECISION WALK", MINT, 21)
        version = "UNTRAINED TEST" if args.iteration == 0 else f"UPDATE {args.iteration or '-'}"
        text(318, 26, version, GOLD, 17)
        text(535, 26, f"L{args.level}     Seed {args.seed}     {args.dr_preset.upper()}", SUB)
        leg = f"TRIAL {trial + 1:02d}" if returning is None else ("RETURN" if returning else "OUTBOUND")
        label = f"{args.directions[trial]:+.0f} deg" if returning is None else f"Trial {trial + 1:02d}"
        text(912, 26, f"{leg}    {label}     {now:05.2f} s")
        text(914, 78, "01   ToF   /   288 x 190", MINT, 19)
        tag = "FROZEN" if frozen else ("NEW" if fresh else "HELD")
        text(1180, 78, tag, GOLD if frozen else INK, 15)
        _depth(image, raw, (914, 100), (348, 230))
        text(914, 350, f"Stamp {stamp:+.2f} s    |    Age {(now - source)*1000:.0f} ms", SUB, 16)
        text(914, 392, "02   Actor input   /   72 x 42", MINT, 19)
        _depth(image, policy, (914, 416), (348, 203))
        valid = policy[policy < FAR]
        near = f"{valid.min():.2f} m" if valid.size else "--"
        text(914, 641, f"Min {near}    |    Valid {valid.size / policy.size:.1%}", SUB, 16)
        _depth(image, np.linspace(NEAR, FAR, 348)[None, :], (914, 664), (348, 9))
        text(914, 694, "0.25 m", INK, 15)
        text(1123, 694, "6 m / no return", SUB, 15)

        # Egocentric overview stays legible when the target is behind the camera.
        cx, cy = (115 if self.scene_x else 98), 151
        draw.ellipse((cx-77, cy-77, cx+77, cy+77), fill="#102635", outline="#6c8696", width=2)
        draw.pieslice((cx-69, cy-69, cx+69, cy+69), -90-V25_HFOV/2, -90+V25_HFOV/2, fill="#18515a")
        draw.polygon([(cx, cy-14), (cx-9, cy+9), (cx, cy+5), (cx+9, cy+9)], fill=INK)
        bearing = math.atan2(cmd[1], cmd[0])
        tx, ty = cx - 54 * math.sin(bearing), cy - 54 * math.cos(bearing)
        draw.ellipse((tx-7, ty-7, tx+7, ty+7), fill=MINT, outline=INK, width=2)
        if uwb_fix is not None:
            _, age, error_m = uwb_fix
            draw.rounded_rectangle((19, 239, 211, 298), radius=8, fill="#102635")
            text(30, 256, f"UWB age   {age*1000:.0f} ms", MINT, 16)
            text(30, 281, f"XY error    {error_m*1000:.0f} mm", INK, 16)
        if relief is not None:
            # Distant rows on top. Positive body Y points left on screen.
            draw.rounded_rectangle((19, 310, 211, 440), radius=8, fill="#102635")
            text(30, 328, "ToF relief    /    3 x 9", MINT, 15)
            for row, values in enumerate(relief[::-1, ::-1]):
                for col, h in enumerate(values):
                    x, y = 30 + col*19, 345 + row*21
                    color = "#274658" if h <= 0. else "#5e978b" if h < .02 else GOLD if h < .045 else "#ff885e"
                    draw.rectangle((x, y, x+16, y+18), fill=color)
            text(30, 422, f"Peak   {relief.max()*1000:.0f} mm", INK, 15)
        if footholds is not None:
            _footholds(draw, footholds)
        if risk is not None:
            _risk_panel(draw, risk, risk_memory, contact, getattr(args, "risk_alpha", None))
        if tracks is not None:
            _track_panel(draw, tracks, now, "V8" if hasattr(args, "risk_alpha") else "V7")
        text(20, 747, f"WAYPOINT    {error:.2f} m    /    {math.degrees(bearing):+.1f} deg", MINT, 19)
        text(421, 747, f"Goal radius {RADIUS:.2f} m", SUB)
        text(643, 747, "Arrow = goal yaw", GOLD)
        text(20, 779, f"x {cmd[0]:+.2f} m     y {cmd[1]:+.2f} m     sin {cmd[2]:+.2f}     "
             f"cos {cmd[3]:+.2f}     remaining {cmd[4]:.2f} s")
        text(914, 747, f"Toy events  {env.toy_count}    |    Peak  {env.toy_peak:.1f} N", GOLD)
        text(914, 779, "Control 50 Hz    /    ToF 10 Hz", SUB)
        return image.tobytes()
