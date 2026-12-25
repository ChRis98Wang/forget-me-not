"""World-space ToF ray-cast mesh spawner for the 12-level dense toy course."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
import numpy as np
import trimesh
from isaaclab.assets import AssetBaseCfg
from pxr import Usd, UsdGeom

from .camera import _MESH_PATH
from .toy_world import MAX_TOY_BOXES, ToyFieldSpec, toy_courses


@sim_utils.configclass
class ToyRayMeshCfg(sim_utils.SpawnerCfg):
    func = None
    scene_name: str = MISSING
    layout_seed: int = MISSING
    max_boxes: int = MAX_TOY_BOXES


def spawn_toy_ray_mesh(
    prim_path: str,
    cfg: ToyRayMeshCfg,
    translation=None,
    orientation=None,
) -> Usd.Prim:
    spec = ToyFieldSpec()
    offsets, boxes, count = toy_courses(cfg.scene_name, cfg.layout_seed, spec=spec, max_boxes=cfg.max_boxes)

    sim = sim_utils.SimulationContext.instance()
    origins = np.asarray(sim.get_clone_plan()["origins"], dtype=np.float32)

    meshes: list[trimesh.Trimesh] = []
    floor_extents = np.array([23.0, spec.lane_spacing * count, 0.10], dtype=np.float32)
    for origin in origins:
        floor = trimesh.creation.box(extents=floor_extents)
        floor.apply_translation(origin + np.array([0.0, 0.0, -0.05], dtype=np.float32))
        meshes.append(floor)

        for lane_idx in range(count):
            y_off = float(offsets[lane_idx])
            for box in boxes[lane_idx]:
                cx, cy, hx, hy, top = [float(v) for v in box]
                if top <= 0.0:
                    continue
                m = trimesh.creation.box(extents=np.array([2.0 * hx, 2.0 * hy, top], dtype=np.float32))
                m.apply_translation(origin + np.array([cx, cy + y_off, 0.5 * top], dtype=np.float32))
                meshes.append(m)

    combined = trimesh.util.concatenate(meshes)
    stage = sim.stage
    usd_mesh = UsdGeom.Mesh.Define(stage, prim_path)
    usd_mesh.CreatePointsAttr(combined.vertices.astype(np.float32))
    usd_mesh.CreateFaceVertexCountsAttr(np.full(len(combined.faces), 3, dtype=np.int32))
    usd_mesh.CreateFaceVertexIndicesAttr(combined.faces.reshape(-1).astype(np.int32))
    usd_mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    return usd_mesh.GetPrim()


ToyRayMeshCfg.func = spawn_toy_ray_mesh


def toy_ray_mesh_cfg(scene_name: str, layout_seed: int, max_boxes: int = MAX_TOY_BOXES) -> AssetBaseCfg:
    return AssetBaseCfg(
        prim_path=_MESH_PATH,
        spawn=ToyRayMeshCfg(scene_name=scene_name, layout_seed=layout_seed, max_boxes=max_boxes),
        init_state=AssetBaseCfg.InitialStateCfg(),
        cloning_contexts=(),
    )
