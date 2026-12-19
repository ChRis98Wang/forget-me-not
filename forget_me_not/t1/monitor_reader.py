"""Incremental, read-only TensorBoard scalar logs for one training run."""
from functools import lru_cache
import json
import math
from pathlib import Path
import struct
import sys


def _checksum():
    # The optional C extension speeds up the first scan of multi-GB histories.
    try:
        from google_crc32c import value
    except ImportError:
        from tensorboard.compat.tensorflow_stub.pywrap_tensorflow import masked_crc32c
        return masked_crc32c

    def masked_crc32c(data):
        crc = value(data)
        return (((crc >> 15) | (crc << 17)) + 0xA282EAD8) & 0xFFFFFFFF

    return masked_crc32c


def _scalar_tensor(tensor):
    # New-style add_scalar and TF 2 store a single number as a TensorProto.
    # Reject strings, images and multi-element tensors before allocating arrays.
    from tensorboard.util.tensor_util import make_ndarray
    if tensor.tensor_shape.unknown_rank or any(d.size != 1 for d in tensor.tensor_shape.dim):
        return None
    try:
        array = make_ndarray(tensor)
        if array.size == 1 and array.dtype.kind in "iuf":
            return float(array.item())
    except (TypeError, ValueError, OverflowError, KeyError):
        pass
    return None


def _snapshot(path):
    s = path.stat()
    return path, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns


def _event_order(path):
    # SummaryWriter can create .2 and .10 during the same second.
    return tuple((0, int(s)) if s.isdecimal() else (1, s) for s in path.name.split("."))


def _append(old, new):
    """Only the last file may grow. Earlier replacements require replaying purges."""
    if not old or len(new) < len(old) or old[:-1] != new[:len(old)-1]:
        return False
    a, b = old[-1], new[len(old)-1]
    return a == b or (a[:3] == b[:3] and a[3] < b[3])


class RunReader:
    """Poll one run directory. Call reload() and read rows under the same lock.

    Rows contain finite scalars, keyed by actual training iteration. No sampling,
    checkpoint loading, or double counting between event and JSONL sources.
    """

    def __init__(self, run_dir):
        self.run_dir = Path(run_dir)
        self.rows = {}
        self.source = "—"
        self.warning = None
        self.revision = 0
        self._files = []
        self._json = []
        self._offset = self._json_offset = 0
        self._events = {}
        self._event_warning = self._json_warning = None

    def reload(self, *, prefer_json=False):
        """Choose JSONL first only for explicit --no-tensorboard resumes."""
        files = []
        try:
            if prefer_json and self._refresh_json():
                self._files, self._events = [], {}
                self.warning = self._json_warning
                return
            for folder in (self.run_dir / "tb", self.run_dir):
                if folder.is_symlink():
                    continue
                files = [_snapshot(p) for p in sorted(folder.glob("events.out.tfevents.*"), key=_event_order)
                         if not p.is_symlink() and p.is_file() and not p.name.endswith(".profile-empty")]
                if files:
                    break
            if files != self._files:
                self.revision += 1
                self._refresh_events(files)
            self.warning = self._event_warning
            if self._events:
                self.rows, self.source = self._events, "TensorBoard"
                self._json = []
                return

            if not self._refresh_json():
                self.rows, self.source = {}, "—"
            self.warning = self.warning or self._json_warning
        except OSError:
            # A file can disappear between listing and reading during rotation.
            self.warning = "本次读取失败，等待下次刷新"

    def _refresh_json(self):
        path = self.run_dir / "metrics.jsonl"
        if not path.is_file() or path.is_symlink():
            if self._json:
                self.revision += 1
            self._json, self._json_warning = [], None
            return False
        log = [_snapshot(path)]
        if self._json != log:
            self.revision += 1
            if not _append(self._json, log):
                self.rows = {}
                self._json_offset = 0
                self._json_warning = None
            self._read_json(path, log[0][3])
            self._json = log
        if self.rows:
            self.source = "JSONL"
            return True
        return False

    def _refresh_events(self, files):
        if not _append(self._files, files):
            self._events = {}
            self._files = []
            self._offset = 0
        self._event_warning = None
        for index in range(max(0, len(self._files)-1), len(files)):
            path, _, _, size, _ = files[index]
            if index >= len(self._files):
                self._offset = 0
            try:
                self._read_events(path, size)
            except ImportError:
                self._event_warning = "未安装 TensorBoard"
                break
            self._files = files[:index+1]

    def _read_events(self, path, size):
        from google.protobuf.message import DecodeError
        from tensorboard.compat.proto.event_pb2 import Event, SessionLog

        # TFRecord: uint64 payload length, masked header CRC, Event, masked data
        # CRC. A bounded snapshot prevents chasing a writer. Retry incomplete
        # records from their own boundary, never from the middle of a protobuf.
        crc = _checksum()
        header_crc = lru_cache(maxsize=128)(crc)
        parse = Event.FromString
        unpack = struct.unpack
        rows = self._events
        with path.open("rb", buffering=256 * 1024) as f:
            f.seek(self._offset)
            while self._offset + 16 <= size:
                header = f.read(12)
                if len(header) != 12:
                    break
                length, checksum = unpack("<QI", header)
                if header_crc(header[:8]) != checksum:
                    self._event_warning = "事件文件尾部校验失败，保留已读记录"
                    break
                if self._offset + length + 16 > size:
                    break
                if length > 64 * 1024 * 1024:  # Ignore very large non-scalar payloads.
                    f.seek(length+4, 1)
                    self._offset += length+16
                    continue
                payload, trailer = f.read(length), f.read(4)
                if len(trailer) != 4:
                    break
                self._offset += length + 16
                if crc(payload) != unpack("<I", trailer)[0]:
                    self._event_warning = "已跳过校验失败的事件"
                    continue
                try:
                    event = parse(payload)
                except DecodeError:
                    self._event_warning = "已跳过损坏的事件"
                    continue
                step = event.step
                if event.HasField("session_log") and event.session_log.status == SessionLog.START:
                    # SummaryWriter(purge_step=start + 1) invalidates the abandoned tail.
                    for i in [i for i in rows if i >= step]:
                        del rows[i]
                    continue
                if step < 0:
                    continue
                wall = event.wall_time
                for v in event.summary.value:
                    if v.HasField("simple_value"):
                        value = v.simple_value
                    elif v.HasField("tensor"):
                        value = _scalar_tensor(v.tensor)
                    else:
                        continue
                    tag = v.tag
                    if value is None or not math.isfinite(value) or not tag or tag in ("iteration", "_wall_time"):
                        continue
                    row = rows.get(step)
                    if row is None:
                        row = rows[step] = {}
                    row[sys.intern(tag)] = value
                    if wall > 0 and math.isfinite(wall):
                        row["_wall_time"] = wall

    def _read_json(self, path, size):
        with path.open("rb") as f:
            f.seek(self._json_offset)
            while self._json_offset < size:
                line = f.readline(size - self._json_offset)
                complete = line.endswith(b"\n")
                try:
                    record = json.loads(line)
                    step = record["iteration"]
                    if type(step) is not int or step < 0:
                        raise ValueError
                    row = {sys.intern(k): float(v) for k, v in record.items()
                           if k not in ("iteration", "_wall_time") and type(v) in (int, float) and math.isfinite(v)}
                    if row:
                        self.rows[step] = row
                except (TypeError, ValueError, KeyError, OverflowError):
                    if complete:
                        self._json_warning = "已跳过损坏的 JSONL 记录"
                if not complete:
                    break  # A complete final object is usable. Retry a torn line on append.
                self._json_offset += len(line)
