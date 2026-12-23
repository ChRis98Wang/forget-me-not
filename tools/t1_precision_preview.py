"""Render a sampled periodic T1 toy map and actual compound footprints as an offline SVG."""
import argparse
from html import escape
from math import radians, tan
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from forget_me_not.t1.depth import V25_HFOV, camera_pose  # noqa: E402
from forget_me_not.t1.precision_terrain import CELLS, V3_LEVELS, PERIOD, SHAPES, sample_scene  # noqa: E402

INK, MUTED, TEAL, ORANGE = "#122b41", "#526e80", "#007d73", "#bd4a16"
NAMES = {"elbow": "L 形", "tee": "T 形", "step": "双层台阶", "zigzag": "错位积木",
         "cross": "十字", "fork": "U 形", "car": "小车", "pyramid": "阶梯塔"}


def text(x, y, value, size=15, color=INK, weight=500, anchor="start"):
    return (f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" '
            f'text-anchor="{anchor}">{escape(str(value))}</text>')


def rect(x, y, w, h, fill, attrs=""):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" {attrs}/>'


def color(z, shade=1.):
    """Continuous height palette in metres."""
    low = np.array([77, 194, 173])
    grad = np.clip((z - .015) / .060, 0, 1)
    return "#%02x%02x%02x" % tuple(np.rint(shade * (low + grad * (np.array([22, 55, 115]) - low))).astype(int))


def objects(boxes, owners):
    # Owner numbers repeat across cells. Keep all pieces of each toy together
    # when wrapping the origin into the centre of the preview.
    for cell, ids in zip(boxes, owners):
        active = cell[:, 4] > 0
        for item in np.unique(ids[active]):
            parts = cell[active & (ids == item)].astype(float)
            parts[:, :2] -= PERIOD * (parts[0, :2] > PERIOD / 2)
            yield parts


def limits(parts):
    lo = (parts[:, :2] - parts[:, 2:4]).min(0)
    hi = (parts[:, :2] + parts[:, 2:4]).max(0)
    return lo, hi


def identify(parts):
    """Recover the actual template from piece extents, undoing independent axis scale and swap."""
    lo, hi = limits(parts)
    sizes = 2 * parts[:, 2:4] / (hi - lo)
    for name in NAMES:
        if len(parts) != len(SHAPES[name]):
            continue
        ref = [(b-a, d-c) for a, b, c, d, _ in SHAPES[name]]
        if np.allclose(sizes, ref, atol=1e-4) or np.allclose(sizes[:, ::-1], ref, atol=1e-4):
            return name
    return None


def detail(parts, name, x, y):
    """Top view and orthographic solid, both computed from the actual sampled boxes."""
    lo, hi = limits(parts)
    dx, dy = hi-lo
    height = parts[:, 4].max()
    result = [rect(x, y, 288, 168, "#f5f8fa", 'rx="12"'),
              text(x+16, y+25, NAMES[name], 16, INK, 700),
              text(x+270, y+25, f'{dx*1000:.0f} × {dy*1000:.0f} × {height*1000:.0f} mm', 14, MUTED, 500, "end")]
    # +X up and +Y left, as on the floor plan.
    scale = 89/max(dx, dy)
    pieces = parts.copy()
    pieces[:, :2] -= (lo+hi)/2
    for a, b, u, v, z in pieces:
        result.append(rect(x+70-(b+v)*scale, y+88-(a+u)*scale, 2*v*scale, 2*u*scale,
                           color(z), 'stroke="#fff" stroke-width=".8"'))
    # Viewed from the negative X,Y quadrant. Far pieces are painted first.
    scale = min(130/(.866*(dx+dy)), 97/(.5*(dx+dy)+height))

    def project(a, b, z):
        px = x+211+.866*(a-b)*scale
        py = y+88+(.5*height-.5*(a+b)-z)*scale
        return f'{px:.2f},{py:.2f}'

    for i in np.argsort(-pieces[:, :2].sum(axis=1)):
        a, b, u, v, z = pieces[i]
        corners = [(a-u, b-v), (a+u, b-v), (a+u, b+v), (a-u, b+v)]
        roof = [project(*c, z) for c in corners]
        base = [project(*c, 0) for c in corners]
        for points, shade in (([base[3], base[0], roof[0], roof[3]], .65),
                              ([base[0], base[1], roof[1], roof[0]], .85), (roof, 1.)):
            result.append(f'<polygon points="{" ".join(points)}" fill="{color(z, shade)}" '
                          'stroke="#fff" stroke-width=".5" stroke-linejoin="round"/>')
    result += [text(x+70, y+155, "俯视", 13, MUTED, anchor="middle"),
               text(x+211, y+155, "轴测", 13, MUTED, anchor="middle")]
    return result


def render(level=4, seed=42):
    density, speed = V3_LEVELS[level]
    sampled = list(objects(*sample_scene(np.random.default_rng(seed), level)))
    pieces = np.concatenate(sampled)
    compound = sum(len(obj) > 1 for obj in sampled)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" lang="zh-CN" viewBox="0 0 1480 1040" '
           'width="1480" height="1040" font-family="Inter, Noto Sans CJK SC, Microsoft YaHei, sans-serif">',
           '<title>T1 全向精准落足 · 周期玩具场与组合几何</title>',
           rect(0, 0, 1480, 1040, "#ecf2f5"),
           text(44, 46, "FORGET-ME-NOT   /   T1", 17, TEAL, 700),
           text(42, 92, "全向精准落足 · 玩具场", 34, INK, 700),
           text(43, 126, f"课程 L{level}    /    种子 {seed}    /    速度上限 {speed:.2f} m/s", 17, MUTED)]
    for i, (label, value) in enumerate((("折算密度 · 每 2.6 m × 1.1 m", f"{density} 件"),
                                       ("本周期玩具", f"{len(sampled):,} 件"),
                                       ("其中组合玩具", f"{compound:,} 件"),
                                       ("有效碰撞体", f"{len(pieces):,} 块"))):
        pos = 550 + i*235
        svg += [text(pos, 60, label, 16, MUTED), text(pos, 105, value, 30, INK, 700)]
    svg += [rect(38, 154, 750, 840, "#fff", 'rx="18"'), rect(810, 154, 632, 840, "#fff", 'rx="18"'),
            text(64, 198, f"周期地图  /  {PERIOD:g} m × {PERIOD:g} m", 21, INK, 700),
            text(762, 197, "↑  +X 前方     ←  +Y 左侧", 16, MUTED, anchor="end"),
            text(830, 198, "本场组合玩具", 21, INK, 700),
            text(1420, 197, "X 尺寸 × Y 尺寸 × 最大高度", 15, MUTED, anchor="end")]
    cx, cy, scale = 413, 569, 690/PERIOD
    svg.append(rect(68, 224, 690, 690, "#f4f8fa"))
    for i in range(CELLS+1):
        d = i*690/CELLS
        svg.append(f'<path d="M{68+d},224 v690 M68,{224+d} h690" stroke="#dce6ea" fill="none"/>')
    # Horizontal field of view only. This does not simulate z clipping or occlusion.
    cam_y = cy - camera_pose("tof_v25")[0][0]*scale
    dy = 345/tan(radians(V25_HFOV/2))
    svg.append(f'<path d="M68,{cam_y-dy} L{cx},{cam_y} L758,{cam_y-dy} V224 H68 Z" fill="#d5e9ff" opacity=".72"/>')
    svg.append(f'<path d="M68,{cam_y-dy} L{cx},{cam_y} L758,{cam_y-dy}" fill="none" stroke="#3976bb" stroke-width="2"/>')
    for a, b, u, v, z in pieces:
        svg.append(rect(cx-(b+v)*scale, cy-(a+u)*scale, 2*v*scale, 2*u*scale, color(z)))
    half = .355*scale
    svg += [rect(cx-half, cy-half, 2*half, 2*half, "#d5f5e4", 'stroke="#138368" stroke-dasharray="4 3"'),
            f'<path d="M{cx},{cy-18} l12,31 -12,-6 -12,6 Z" fill="{INK}"/>',
            f'<circle cx="{cx}" cy="{cam_y}" r="4" fill="#3976bb"/>']
    for vx, vy, label in ((-1, 0, "侧向目标"), (0, 1, "后方目标")):
        a, b = cx+vx*2.6*scale, cy+vy*2.6*scale
        svg += [f'<path d="M{cx+vx*half},{cy+vy*half} L{a},{b}" stroke="{ORANGE}" stroke-width="2" stroke-dasharray="6 6"/>',
                f'<circle cx="{a}" cy="{b}" r="8" fill="#fff" stroke="{ORANGE}" stroke-width="3"/>',
                rect(a-43, b+14, 86, 27, "#fff2df", 'rx="6"'),
                text(a, b+33, label, 15, ORANGE, 700, "middle")]
    svg += [text(68, 943, f"蓝色扇区   ToF 水平 {V25_HFOV:g}°", 16, "#2b66a7", 700),
            text(307, 943, "绿色方框   起步净空", 16, TEAL, 700),
            text(530, 943, "橙色虚线   独立目标示意", 16, ORANGE, 700),
            text(68, 975, "高度", 15, MUTED)]
    for i in range(5):
        svg += [rect(128+i*118, 961, 24, 14, color(.015*(i+1)), 'rx="3"'),
                text(160+i*118, 975, f"{15*(i+1)} mm", 15, MUTED)]
    examples = {}
    for obj in sampled:
        if len(obj) > 1:
            examples.setdefault(identify(obj), obj)
    for i, name in enumerate(n for n in NAMES if n in examples):
        svg += detail(examples[name], name, 830+(i%2)*302, 224+(i//2)*180)
    svg += [text(830, 961, "每件取自本场，局部独立放大。各部件共用一个玩具编号。", 16, MUTED),
            text(42, 1024, "单次地形采样示例。训练时每个环境会随机拼接地图单元。视场仅示意水平方向，未计遮挡。目标点不代表运动轨迹。", 15, MUTED),
            '</svg>']
    return '\n'.join(svg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", type=int, choices=tuple(V3_LEVELS), default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=Path("precision.svg"))
    args = parser.parse_args()
    if args.seed < 0 or args.out.suffix.lower() != ".svg":
        parser.error("Use a nonnegative seed and an .svg output path")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render(args.level, args.seed), encoding="utf-8")
    print(args.out.resolve())


if __name__ == "__main__":
    main()
