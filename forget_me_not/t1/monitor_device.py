"""Record the trainer's CUDA mapping. The read-only monitor needs only the stdlib."""
from collections import defaultdict
from functools import lru_cache
import os
from pathlib import Path
import re
import socket
import time

_PROC = Path("/proc")
_GPU = re.compile(r"(?:[0-9]{1,5}|(?:GPU-|MIG-(?:GPU-)?)[a-fA-F0-9][a-fA-F0-9-]{0,35}"
                  r"(?:/[0-9]{1,5}/[0-9]{1,5})?)")
_UUID = r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}"
GPU_UUID = re.compile(r"GPU-" + _UUID)
_MIG_UUID = re.compile(r"MIG-(?:" + _UUID + r"|GPU-" + _UUID + r"/[0-9]{1,5}/[0-9]{1,5})")
_CUDA = re.compile(r"cuda(?::([0-9]{1,5}))?")


def _visible_devices(value):
    """CUDA allows abbreviated UUIDs in masks. Discard the whole mask if a token is invalid."""
    if not isinstance(value, str) or len(value) > 65536:
        return []
    tokens = [v.strip() for v in value.split(",")]
    return tokens if all(_GPU.fullmatch(v) for v in tokens) else []


def launch_metadata(device, cuda):
    """Capture the selected device once per invocation, including after resume."""
    result = dict(host=socket.gethostname(), pid=os.getpid(), wall_time=time.time(),
                  cuda_visible_devices=None, cuda_device_order=None, physical_device_hint=None,
                  gpu_uuid=None)
    match = _CUDA.fullmatch(str(device))
    if not match:
        return result
    # resolve_device has already resolved "cuda" to a local ordinal.
    index = int(match[1] or 0)
    order = os.environ.get("CUDA_DEVICE_ORDER")
    if order in ("PCI_BUS_ID", "FASTEST_FIRST"):
        result["cuda_device_order"] = order
    visible = _visible_devices(os.environ.get("CUDA_VISIBLE_DEVICES"))
    if visible:
        result["cuda_visible_devices"] = ",".join(visible)
        if index < len(visible):
            result["physical_device_hint"] = visible[index]
    try:
        uuid = getattr(cuda.get_device_properties(index), "uuid", None)
    except (AttributeError, RuntimeError, AssertionError, OSError, ValueError):
        uuid = None
    if uuid:
        token = str(uuid)
        if not token.startswith(("GPU-", "MIG-")):
            token = "GPU-" + token
        if _GPU.fullmatch(token):
            result["gpu_uuid"] = token
    return result


@lru_cache(maxsize=2)
def _writers(bucket):
    """Index Linux flock owners once per refresh interval, never enumerate all processes."""
    owners = {}
    try:
        with (_PROC / "locks").open() as locks:
            for line in locks:
                parts = line.split()
                if len(parts) >= 6 and parts[1:4] == ["FLOCK", "ADVISORY", "WRITE"]:
                    owners[parts[5]] = int(parts[4])
    except (OSError, ValueError):
        pass
    return owners


@lru_cache(maxsize=256)
def _legacy_device(run_dir, bucket):
    """Return (inferred GPU, lock holder PID). Device inference also requires metrics."""
    try:
        lock = run_dir / ".training.lock"
        if not hasattr(os, "getuid") or lock.is_symlink():
            return None, None
        stat = lock.stat()
        key = f"{os.major(stat.st_dev):02x}:{os.minor(stat.st_dev):02x}:{stat.st_ino}"
        pid = _writers(bucket).get(key)
        if not pid or pid < 1 or stat.st_uid != os.getuid():
            return None, None
        process = _PROC / str(pid)
        if process.stat().st_uid != os.getuid():
            return None, None
        # A shared filesystem or PID reuse must not associate another trainer.
        metrics = str((run_dir / "metrics.jsonl").resolve())
        writing = holding = False
        devices = set()
        for fd in (process / "fd").iterdir():
            try:
                target = os.readlink(fd)
            except OSError:
                continue  # Closed between listing and reading.
            writing |= target == metrics
            holding |= target == str(lock)
            match = re.fullmatch(r"/dev/nvidia([0-9]+)", target)
            if match:
                devices.add(match[1])
        if writing and len(devices) == 1:
            return devices.pop(), pid
        if holding or writing:
            return None, pid
    except (OSError, ValueError, RuntimeError):
        pass
    return None, None


def local_writer(run_dir, scan):
    """Read-only evidence of a local writer. A configured PID or a leftover file is insufficient."""
    return _legacy_device(run_dir, scan)[1]


def device_for_run(config: dict, run_dir: Path, scan=None) -> dict:
    """Never equate a CUDA ordinal (usually cuda:0) with a physical GPU number."""
    runtime = config.get("runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    host, pid = runtime.get("host"), runtime.get("pid")
    result = dict(label="—", host=host if isinstance(host, str) else None,
                  pid=pid if type(pid) is int and pid > 0 else None, inferred=False,
                  logical=None, recorded=None, visible=None, uuid=None)
    device = config.get("device")
    if device == "cpu":
        result.update(label="CPU", logical="cpu")
    elif isinstance(device, str) and _CUDA.fullmatch(device):
        visible = _visible_devices(runtime.get("cuda_visible_devices"))
        result.update(label=device, logical=device, visible=",".join(visible) or None)
        uuid = runtime.get("gpu_uuid")
        if isinstance(uuid, str) and (GPU_UUID.fullmatch(uuid) or _MIG_UUID.fullmatch(uuid)):
            result["uuid"] = uuid
        hint = runtime.get("physical_device_hint")
        if not isinstance(hint, str) or not _GPU.fullmatch(hint):
            hint = result["uuid"]
        if not runtime:
            hint, pid = _legacy_device(Path(run_dir), scan if scan is not None else int(time.monotonic() // 15))
            if hint:
                result.update(host=socket.gethostname(), pid=pid, inferred=True)
        if hint:
            result["recorded"] = result["label"] = f"GPU {hint}" if hint.isdecimal() else hint
    return result


def _binding(name, run_id=None):
    return dict(id=run_id, name=name, plan=None, uuid=None, verified=None, issues=[])


def device_bindings(runs, gpu_plan, scanning=False, hidden_names=()):
    """Check every discovered run before UI filtering. Labels never prove device identity."""
    bindings = [_binding(run["name"], run["id"]) for run in runs]
    names = defaultdict(list)
    for item in bindings:
        name = item["name"]
        names[name].append(item)
        if "/" in name:
            names[name.rsplit("/", 1)[1]].append(item)
    # Filtering history must never turn an ambiguous short name into an apparent match.
    for name in hidden_names:
        names[name].append(None)
        if "/" in name:
            names[name.rsplit("/", 1)[1]].append(None)

    unmatched = []
    for name, spec in gpu_plan.items():
        matches = names[name]
        if len(matches) == 1 and matches[0] is not None:
            item = matches[0]
            if item["plan"]:
                item["issues"].append("duplicate")
                continue
        else:
            item = _binding(name)
            if len(matches) > 1:
                item["issues"].append("ambiguous")
            else:
                item["issues"].append("scanning" if scanning else "history" if matches else "missing")
            unmatched.append(item)
        slot, _, uuid = str(spec).partition("@")
        item.update(plan="GPU " + slot, uuid=uuid or None)

    by_uuid, by_slot = defaultdict(list), defaultdict(list)
    missing_uuid = set()
    for run, item in zip(runs, bindings):
        device, status = run["device"], run["status"]
        active = status == "fresh" or run.get("running", False)
        actual = device.get("recorded") or ""
        numeric = re.fullmatch(r"GPU [0-9]+", actual)
        # A full UUID in the selected mask is usable if the CUDA build cannot report one.
        # Prefer the runtime UUID over any ordinal, mask, or manual display override.
        guid = (device.get("uuid") or (actual if GPU_UUID.fullmatch(actual) else "")).lower()
        cpu = device.get("logical") == "cpu" or device.get("label") == "CPU"
        issues = item["issues"]
        if item["plan"]:
            if cpu:
                issues.append("mismatch")
            elif item["uuid"]:
                if not guid:
                    issues.append("uuid_unknown")
                elif guid != item["uuid"].lower():
                    issues.append("uuid_mismatch")
                else:
                    item["verified"] = item["plan"]
            elif not numeric:
                issues.append("index_unknown")
            elif actual != item["plan"]:
                issues.append("mismatch")
            if status in ("stale", "waiting", "error"):
                issues.append(status)
        elif not actual and not guid and not cpu and active:
            issues.append("unknown")
        comparable = item["verified"] or (actual if numeric else None)
        if device.get("mapped") and comparable and device["label"] != comparable:
            issues.append("label_conflict")
        if not active:
            continue
        if guid:
            by_uuid[guid].append(item)
        if numeric and device.get("host"):
            key = (device["host"], actual)
            by_slot[key].append(item)
            if not guid:
                missing_uuid.add(key)

    # Container ordinals can coincide on different devices. Compare host + card
    # only when at least one fresh run on that card has no UUID.
    for group in [*by_uuid.values(), *(by_slot[key] for key in missing_uuid)]:
        if len(group) > 1:
            for item in group:
                if "shared" not in item["issues"]:
                    item["issues"].append("shared")
    return bindings + unmatched
