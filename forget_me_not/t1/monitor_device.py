"""Record the trainer's CUDA mapping. The read-only monitor needs only the stdlib."""
from functools import lru_cache
import os
from pathlib import Path
import re
import socket
import time

_PROC = Path("/proc")
_GPU = re.compile(r"(?:[0-9]+|(?:GPU-|MIG-(?:GPU-)?)[a-fA-F0-9-]+(?:/[0-9]+/[0-9]+)?)")
_CUDA = re.compile(r"cuda(?::([0-9]{1,5}))?")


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
    visible = [v.strip() for v in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")]
    if all(_GPU.fullmatch(v) for v in visible):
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
    """Best effort on the training host. Never read process arguments or environments."""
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
        writing = False
        devices = set()
        for fd in (process / "fd").iterdir():
            try:
                target = os.readlink(fd)
            except OSError:
                continue  # Closed between listing and reading.
            writing |= target == metrics
            match = re.fullmatch(r"/dev/nvidia([0-9]+)", target)
            if match:
                devices.add(match[1])
        if writing and len(devices) == 1:
            return devices.pop(), pid
    except (OSError, ValueError, RuntimeError):
        pass
    return None, None


def device_for_run(config: dict, run_dir: Path) -> dict:
    """Never equate a CUDA ordinal (usually cuda:0) with a physical GPU number."""
    runtime = config.get("runtime")
    runtime = runtime if isinstance(runtime, dict) else {}
    host, pid = runtime.get("host"), runtime.get("pid")
    result = dict(label="—", host=host if isinstance(host, str) else None,
                  pid=pid if type(pid) is int and pid > 0 else None, inferred=False)
    device = config.get("device")
    if device == "cpu":
        result["label"] = "CPU"
    elif isinstance(device, str) and _CUDA.fullmatch(device):
        result["label"] = device
        hint = runtime.get("physical_device_hint") or runtime.get("gpu_uuid")
        if not runtime:
            hint, pid = _legacy_device(Path(run_dir), int(time.monotonic() // 15))
            if hint:
                result.update(host=socket.gethostname(), pid=pid, inferred=True)
        if isinstance(hint, str) and _GPU.fullmatch(hint):
            result["label"] = f"GPU {hint}" if hint.isdecimal() else hint
    return result
