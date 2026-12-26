"""Author the pinned Q1 V3 as a local OpenUSD articulation for Isaac Lab Newton."""

from __future__ import annotations

from math import degrees
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

from q1_core.contract import JOINTS, NOMINAL
from q1_core.prepare import MESH_FREE_SHA256, load_model

if TYPE_CHECKING:
    from isaaclab.assets import ArticulationCfg

STAND_HEIGHT = 0.419
_ORIGIN = "0 0 0"
_IDENTITY = "1 0 0 0"
_AXES = {(1., 0., 0.): "X", (0., 1., 0.): "Y", (0., 0., 1.): "Z"}
_CONVERSION_VERSION = 1


def _numbers(value: str) -> tuple[float, ...]:
    return tuple(map(float, value.split()))


def _write_usd(model: ET.Element, target: Path) -> None:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    root_path = "/Q1"
    robot = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    stage.SetDefaultPrim(robot)
    UsdGeom.Scope.Define(stage, f"{root_path}/Joints")

    material = UsdShade.Material.Define(stage, f"{root_path}/Rubber")
    friction = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    friction.CreateStaticFrictionAttr(0.6)
    friction.CreateDynamicFrictionAttr(0.6)
    friction.CreateRestitutionAttr(0.0)

    def rotation(element: ET.Element) -> Gf.Quatd:
        w, x, y, z = _numbers(element.get("quat", _IDENTITY))
        return Gf.Quatd(w, Gf.Vec3d(x, y, z)).GetNormalized()

    def position(element: ET.Element) -> Gf.Vec3d:
        return Gf.Vec3d(*_numbers(element.get("pos", _ORIGIN)))

    def transform(element: ET.Element) -> Gf.Matrix4d:
        return Gf.Matrix4d().SetRotate(rotation(element)).SetTranslateOnly(position(element))

    def add_collider(geom: ET.Element, path: str) -> None:
        size = _numbers(geom.attrib["size"])
        kind = geom.attrib["type"]
        if kind == "box":
            shape = UsdGeom.Cube.Define(stage, path)
            shape.CreateSizeAttr(2.0)
        elif kind == "cylinder":
            shape = UsdGeom.Cylinder.Define(stage, path)
            shape.CreateAxisAttr(UsdGeom.Tokens.z)
            shape.CreateRadiusAttr(size[0])
            shape.CreateHeightAttr(2.0 * size[1])
        elif kind == "sphere":
            shape = UsdGeom.Sphere.Define(stage, path)
            shape.CreateRadiusAttr(size[0])
        else:
            raise ValueError(f"Unsupported Q1 collision geometry {kind}")

        shape.AddTransformOp().Set(transform(geom))
        if kind == "box":
            shape.AddScaleOp().Set(Gf.Vec3f(*size))
        shape.CreateDisplayColorAttr([Gf.Vec3f(*_numbers(geom.get("rgba", "0.6 0.6 0.6 1"))[:3])])
        prim = shape.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, materialPurpose="physics")

    def add_body(body: ET.Element, parent_path: str | None, parent_pose: Gf.Matrix4d) -> None:
        name = body.attrib["name"]
        path = f"{root_path}/{name}"
        link = UsdGeom.Xform.Define(stage, path)
        prim = link.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        # The authored rest pose has a pelvis at the origin so that the spawner
        # can set its world pose. Rigid bodies are siblings in USD.
        local_pose = Gf.Matrix4d(1.0) if parent_path is None else transform(body)
        world_pose = local_pose * parent_pose
        link.AddTransformOp().Set(world_pose)

        inertia = body.find("inertial")
        mass = UsdPhysics.MassAPI.Apply(prim)
        mass.CreateMassAttr(float(inertia.attrib["mass"]))
        mass.CreateCenterOfMassAttr(Gf.Vec3f(position(inertia)))
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*_numbers(inertia.attrib["diaginertia"])))
        mass.CreatePrincipalAxesAttr(Gf.Quatf(rotation(inertia)))

        for index, geom in enumerate(body.findall("geom")):
            geom_name = geom.get("name", f"collision_{index}")
            add_collider(geom, f"{path}/{geom_name}")

        source_joint = body.find("joint")
        if parent_path is None:
            UsdPhysics.ArticulationRootAPI.Apply(prim)
        else:
            if source_joint is None:
                joint = UsdPhysics.FixedJoint.Define(stage, f"{root_path}/Joints/{name}_fixed")
                pivot = Gf.Vec3d(0.0)
            else:
                joint = UsdPhysics.RevoluteJoint.Define(stage, f"{root_path}/Joints/{source_joint.attrib['name']}")
                pivot = position(source_joint)
                joint.CreateAxisAttr(_AXES[_numbers(source_joint.attrib["axis"])])
                low, high = _numbers(source_joint.attrib["range"])
                joint.CreateLowerLimitAttr(degrees(low))
                joint.CreateUpperLimitAttr(degrees(high))

            joint.CreateBody0Rel().SetTargets([parent_path])
            joint.CreateBody1Rel().SetTargets([path])
            joint.CreateLocalPos0Attr(Gf.Vec3f(local_pose.Transform(pivot)))
            joint.CreateLocalRot0Attr(Gf.Quatf(rotation(body)))
            joint.CreateLocalPos1Attr(Gf.Vec3f(pivot))
            joint.CreateLocalRot1Attr(Gf.Quatf(1.0))
            joint.CreateCollisionEnabledAttr(False)

        for child in body.findall("body"):
            add_body(child, path, world_pose)

    add_body(model.find("worldbody/body[@name='pelvis']"), None, Gf.Matrix4d(1.0))
    if not stage.GetRootLayer().Export(str(target)):
        raise OSError(f"Could not write Q1 USD to {target}")


def robot_cfg(model_path: str | Path, cache_dir: str | Path) -> ArticulationCfg:
    """Verify the external XML and cache a self-contained, mesh-free USD locally."""
    from isaaclab.actuators import IdealPDActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.sim import UsdFileCfg

    from q1_core.randomization import ARMATURE, KD, KP

    model = ET.fromstring(load_model(model_path))
    cache = Path(cache_dir).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    usd_path = cache / f"q1-v3-{MESH_FREE_SHA256}-v{_CONVERSION_VERSION}.usda"
    if not usd_path.is_file():
        with TemporaryDirectory(dir=cache) as scratch:
            pending = Path(scratch) / usd_path.name
            _write_usd(model, pending)
            # Concurrent conversions publish the same complete, self-contained USD.
            pending.replace(usd_path)

    torque = {
        joint.attrib["name"]: _numbers(joint.attrib["actuatorfrcrange"])[1]
        for joint in model.iter("joint")
    }
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        articulation_root_prim_path="/pelvis",
        spawn=UsdFileCfg(usd_path=str(usd_path)),
        joint_ordering=JOINTS,
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, STAND_HEIGHT),
            joint_pos=dict(zip(JOINTS, map(float, NOMINAL), strict=True)),
        ),
        actuators={"body": IdealPDActuatorCfg(
            joint_names_expr=list(JOINTS),
            stiffness=dict(zip(JOINTS, map(float, KP), strict=True)),
            damping=dict(zip(JOINTS, map(float, KD), strict=True)),
            armature=dict(zip(JOINTS, map(float, ARMATURE), strict=True)),
            actuator_effort_limit=torque,
            joint_effort_limit=torque,
        )},
    )
