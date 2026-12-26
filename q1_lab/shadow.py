"""Replay recorded Q1 actor observations offline and log predicted joint targets."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree as ET

import numpy as np
import torch

from q1_core import ACTOR_SHAPES, JOINTS, Camera, action_target
from q1_core.prepare import load_model
from q1_core.registry import task_spec

from .__main__ import _agent, _load_checkpoint
from .family import FAMILY


def read_recording(path: Path, camera: Camera) -> tuple[dict[str, np.ndarray], np.ndarray, bool]:
    """Read legacy [T,…] or synchronized native [T,B,…] actor sensor arrays."""
    loaded = np.load(path, allow_pickle=False)
    if not isinstance(loaded, np.lib.npyio.NpzFile):
        raise ValueError("shadow input must be an actor-only NPZ archive")
    required = set(ACTOR_SHAPES)
    with loaded as archive:
        names = set(archive.files)
        if len(names) != len(archive.files) or names not in (required, required | {"reset"}):
            raise ValueError("shadow NPZ requires exactly the actor sensor fields and optional reset")
        depth = archive["depth"]
        if depth.ndim not in (3, 4) or depth.shape[-2:] != (camera.height, camera.width):
            raise ValueError("depth shape must be [T,H,W] or [T,B,H,W] at checkpoint resolution")
        batched = depth.ndim == 4
        leading = depth.shape[:-2]
        if min(leading) < 1:
            raise ValueError("shadow NPZ requires a nonempty time axis and batch")
        arrays = {"depth": depth}
        for key, shape in ACTOR_SHAPES.items():
            value = arrays[key] if key == "depth" else archive[key]
            shape = (camera.height, camera.width) if shape is None else shape
            if value.shape != (*leading, *shape) or value.dtype != np.float32 or not np.isfinite(value).all():
                raise ValueError(f"invalid shadow sensor field {key}: expected finite float32 {(*leading, *shape)}")
            arrays[key] = value if batched else value[:, None]
        if "reset" in names:
            reset = archive["reset"]
            if (reset.shape != leading or reset.dtype.kind not in "biuf"
                    or not np.isin(reset, (0, 1)).all() or not np.all(reset[0])):
                raise ValueError("reset must be binary, match the time and batch axes, and start every row stream")
            reset = reset.astype(bool, copy=False)
        else:
            reset = np.zeros(leading, dtype=bool)
            reset[0] = True
    if (np.any(depth < 0) or np.any(arrays["age"] < 0)
            or not np.isin(arrays["valid"], (0.0, 1.0)).all()
            or not np.array_equal(arrays["valid"][..., 0] != 0, np.any(arrays["depth"] != 0, axis=(-2, -1)))):
        raise ValueError("shadow depth must be nonnegative and consistent with nonnegative age and binary valid")
    return arrays, reset if batched else reset[:, None], batched


@torch.no_grad()
def replay(checkpoint: Path, model_path: Path, recording: Path, *,
           task: str | None = None, device: str = "cpu") -> dict[str, np.ndarray]:
    payload = _load_checkpoint(checkpoint, torch)
    camera = Camera(**payload["camera"])
    raw, reset, batched = read_recording(recording, camera)
    mode = task_spec(FAMILY, task or payload["settings"]["task"]).mode
    settings = dict(payload["settings"], num_envs=reset.shape[1], device=device)
    model = ET.fromstring(load_model(model_path))
    ranges = {joint.attrib["name"]: joint.attrib["range"] for joint in model.iter("joint")}
    limits = np.asarray([ranges[joint].split() for joint in JOINTS], dtype=np.float32)
    agent = _agent(model_path, camera, settings)
    agent.load_state_dict(payload["agent"])
    actions = []
    for tick, mask in enumerate(reset):
        policy = {key: torch.as_tensor(value[tick], device=device) for key, value in raw.items()}
        action = agent.act({"policy": policy}, torch.as_tensor(mask, device=device), training=False)
        actions.append(action.cpu().numpy())
    action = np.stack(actions)
    targets = np.stack([action_target(row, mode) for row in action.reshape(-1, len(JOINTS))]).reshape(action.shape)
    targets = np.clip(targets, limits[:, 0], limits[:, 1])
    if not batched:
        action, targets, reset = action[:, 0], targets[:, 0], reset[:, 0]
    return {"action": action, "joint_target_rad": targets, "reset": reset}


def write_predictions(path: Path, predictions: dict[str, np.ndarray]) -> None:
    if path.suffix not in (".npz", ".jsonl"):
        raise ValueError("shadow output must have a .npz or .jsonl extension")
    if path.exists():
        raise FileExistsError(f"shadow output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".shadow-", suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            if path.suffix == ".npz":
                np.savez_compressed(stream, **predictions)
            else:
                for tick, rows in enumerate(zip(*predictions.values(), strict=True)):
                    row = {key: value.tolist() for key, value in zip(predictions, rows, strict=True)}
                    stream.write((json.dumps(dict(tick=tick, **row), allow_nan=False) + "\n").encode())
            stream.close()
            path.hardlink_to(temporary)
        finally:
            temporary.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--model", type=Path, help="verified Q1 V3 XML (defaults to Q1_MODEL)")
    parser.add_argument("--input", required=True, type=Path, help="50 Hz actor-only NPZ recording")
    parser.add_argument("--out", required=True, type=Path, help="new .npz or .jsonl prediction log")
    parser.add_argument("--task", help="control map for cross-task recordings (defaults to the checkpoint task)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    model = args.model or os.environ.get("Q1_MODEL")
    if not model or args.threads < 1:
        parser.error("set --model or Q1_MODEL and use a positive --threads value")
    torch.set_num_threads(args.threads)
    predictions = replay(args.checkpoint, Path(model), args.input, task=args.task, device=args.device)
    write_predictions(args.out, predictions)
    steps = predictions["action"].shape[0]
    environments = predictions["action"].shape[1] if predictions["action"].ndim == 3 else 1
    print(json.dumps(dict(family=FAMILY, steps=steps, environments=environments, predictions=steps * environments)))


if __name__ == "__main__":
    main()
