"""Read a pinned external QYRO Q1 V3 model for CPU MuJoCo.

The conversion matches the public ScaleBFM Q1 contact approximation. It
preserves the factory kinematics, explicit inertials, joint limits, and
primitive collisions. Five small spheres replace each ankle collision mesh
and the head collision mesh is removed. Model files stay external.
"""

import argparse
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree as ET


MODEL_REVISION = "9657817ba375f41b0e5d2b62d8d6b72b757cdf4f"
RAW_SHA256 = "f427baa7c37905358ad86499a3df654c7676eec5658c2d3da356863bcde571cc"
MESH_FREE_SHA256 = "4dbedd98663a2e044492721d70a5b460e4c1a0978cb9fb4bd4509189298176cf"
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_SPHERE_POSITIONS = (
    "-0.05 0.023 -0.0391",
    "-0.05 -0.023 -0.0391",
    "0.095 0.023 -0.0391",
    "0.095 -0.023 -0.0391",
    "0.12 0.0 -0.035",
)
_FOOT_RADIUS_XML = ".002"
FOOT_SPHERE_RADIUS = float(_FOOT_RADIUS_XML)
_MAX_XML_BYTES = 100_000


def load_model(path: str | Path) -> bytes:
    """Return verified mesh-free XML bytes for the given raw or prepared path."""
    path = Path(path).expanduser()
    with path.open("rb") as source:
        contents = source.read(_MAX_XML_BYTES + 1)
    if len(contents) > _MAX_XML_BYTES:
        raise ValueError(f"External Q1 XML exceeds {_MAX_XML_BYTES} bytes ({path})")

    contents = contents.replace(b"\r\n", b"\n")
    digest = sha256(contents).hexdigest()
    if digest == MESH_FREE_SHA256:
        return contents
    if digest != RAW_SHA256:
        raise ValueError(f"Unsupported Q1 XML at {path} (SHA-256 {digest})")

    root = ET.fromstring(contents)
    for asset in root.findall("asset"):
        for mesh in asset.findall("mesh"):
            asset.remove(mesh)

    for body in root.iter("body"):
        for geom in body.findall("geom[@type='mesh']"):
            body.remove(geom)

    for name in FOOT_BODIES:
        ankle = root.find(f".//body[@name='{name}']")
        if ankle is None:
            raise ValueError(f"Expected ankle body {name} in pinned Q1 XML")
        for index, position in enumerate(FOOT_SPHERE_POSITIONS):
            ET.SubElement(
                ankle,
                "geom",
                name=f"{name}_foot_{index}",
                type="sphere",
                size=_FOOT_RADIUS_XML,
                pos=position,
            )

    model = ET.tostring(root, encoding="utf-8")
    if sha256(model).hexdigest() != MESH_FREE_SHA256:
        raise ValueError("Mesh-free model did not match the verified Q1 conversion")
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="external Q1 V3 XML")
    parser.add_argument("--out", type=Path, required=True, help="new external XML path")
    args = parser.parse_args()
    try:
        model = load_model(args.source)
        output = args.out.expanduser()
        with output.open("xb") as stream:
            stream.write(model)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Prepared {output} (SHA-256 {MESH_FREE_SHA256})")


if __name__ == "__main__":
    main()
