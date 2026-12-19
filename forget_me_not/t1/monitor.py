"""Read-only T1 monitoring dashboard. Run ./t1.sh monitor --help."""
import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache, partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, urlsplit

from .monitor_device import GPU_UUID, device_bindings, device_for_run, local_writer
from .monitor_reader import RunReader
from .monitor_stats import summarize

PAGE = Path(__file__).with_name("monitor.html")
CONFIG = re.compile(r"config_(\d+)\.json$")
EVENTS = "events.out.tfevents."
RECENT_SECONDS = 30 * 60
MAX_COMPARE = 8


class HistoryError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class RunLocation:
    path: Path
    name: str
    updated: float | None
    unique: bool


@dataclass(frozen=True)
class Published:
    data: dict
    archive: dict
    current: dict


def discover(roots, *, scan=None):
    """Accept one run, its tb directory or multiple training roots. Never follow nested symlinks."""
    found = {}
    for root in roots:
        root = Path(root).expanduser().resolve()
        if root.name == "tb" and root.is_dir():
            root = root.parent
        if not root.is_dir():
            continue
        for folder, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d not in ("__pycache__", "node_modules")]
            path = Path(folder)
            if any(f.startswith(EVENTS) for f in files):
                if path.name == "tb":
                    path = path.parent
            elif "metrics.jsonl" not in files and not any(CONFIG.fullmatch(f) for f in files):
                # The trainer takes its lock before preparing the model and opening logs.
                if ".training.lock" not in files or not local_writer(path, scan if scan is not None else object()):
                    continue
            name = str(path.relative_to(root)) if path != root else path.name
            if len(roots) > 1 and path != root:
                name = root.name + "/" + name
            found.setdefault(path, name)
    # Multiple projects often have roots named "runs" and the same task names.
    # Disambiguate before mapping cards or rendering the run selector.
    names = list(found.values())
    for folder, label in list(found.items()):
        if names.count(label) > 1:
            for width in range(2, len(folder.parts)+1):
                suffix = folder.parts[-width:]
                if not any(other != folder and other.parts[-width:] == suffix for other in found):
                    found[folder] = "/".join(suffix)
                    break
    return found


def read_config(path, at_step=None):
    options = sorted(((int(m[1]), p) for p in path.glob("config_*.json")
                      if (m := CONFIG.fullmatch(p.name))), reverse=True)
    for start, filename in options:
        # A resumed invocation writes config_N before collecting iteration N+1.
        if at_step is not None and start >= at_step:
            continue
        try:
            if filename.is_symlink() or filename.stat().st_size > 4_000_000:
                continue
            data = json.loads(filename.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except (OSError, ValueError):
            continue
    return {}


def _mtime(path):
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def _last_activity(path, *, strict=False):
    """Check file metadata only. Do not open old training logs or use the directory mtime."""
    latest = 0
    for folder in (path, path / "tb"):
        if folder.is_symlink():
            if strict:
                raise HistoryError(404, "历史目录不可用")
            continue
        for file in folder.glob("*"):
            name = file.name
            if name == "metrics.jsonl" or CONFIG.fullmatch(name) or (
                    name.startswith(EVENTS) and not name.endswith(".profile-empty")):
                if not file.is_symlink() and file.is_file():
                    latest = max(latest, _mtime(file) or 0)
                elif strict:
                    raise HistoryError(404, "历史日志不可用")
    return latest


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _key(path):
    import hashlib
    return hashlib.sha256(os.fsencode(path)).hexdigest()[:16]


def render_page(snapshot=None):
    raw = "null" if snapshot is None else _json(snapshot).replace("<", r"\u003c")
    return PAGE.read_text(encoding="utf-8").replace("/*BOOT_DATA*/null", raw, 1)


class Dashboard:
    def __init__(self, roots, gpu_map=None, refresh=15, stale_after=180, target=None, gpu_plan=None,
                 include_history=False):
        self.roots = roots
        self.gpu_map = gpu_map or {}
        self.gpu_plan = gpu_plan or {}
        self.refresh, self.stale_after, self.target = refresh, stale_after, target
        self.include_history = include_history
        self.recent_seconds = max(RECENT_SECONDS, stale_after)
        self.readers = {}
        self.cache = {}
        self._published = Published(self._report([], True), {}, {})
        self._rows_lock = threading.Lock()
        self._history_slots = threading.BoundedSemaphore(2)
        # Hold only the small summaries, never an old RunReader's full scalar history.
        self._summary_for = lru_cache(maxsize=MAX_COMPARE)(self._read_history)

    @property
    def data(self):
        return self._published.data

    def _report(self, runs, scanning=False, hidden_names=(), excluded=0):
        return dict(runs=runs, gpu_plan=self.gpu_plan,
                    bindings=device_bindings(runs, self.gpu_plan, scanning, hidden_names if self.gpu_plan else ()),
                    history_excluded=excluded, include_history=self.include_history, recent_seconds=self.recent_seconds,
                    generated=time.time(), scanning=scanning, refresh=self.refresh, stale_after=self.stale_after)

    def _read(self, path, name, unique, scan, *, archived=False, at_step=None, live_reader=None):
        cfg = read_config(path, at_step)
        prefer_json = cfg.get("tensorboard") is False
        if live_reader is not None:
            # The caller holds _rows_lock. RunReader may update a scalar row in place,
            # so a shallow copy alone would race an incremental TensorBoard refresh.
            reader = live_reader
        elif archived or path not in self.readers:
            # Initial disk scans can be slow. Publish this reader only after reload.
            reader = RunReader(path)
            reader.reload(prefer_json=prefer_json)
            if not archived:
                with self._rows_lock:
                    self.readers[path] = reader
        else:
            reader = self.readers[path]
            with self._rows_lock:
                reader.reload(prefer_json=prefer_json)
        rows = reader.rows
        if at_step is not None:
            rows = {step: row for step, row in rows.items() if step <= at_step}
        last = max(rows, default=None)
        # T1 writes many individual scalar records. Never combine the new
        # reward with counters from the preceding iteration mid-flush.
        if reader.source == "TensorBoard" and last is not None and "samples_per_s" not in rows[last]:
            previous = max((s for s in rows if s < last), default=None)
            if previous is not None and "samples_per_s" in rows[previous]:
                rows = rows.copy()
                del rows[last]
                last = previous
        if at_step is not None:
            if last is None:
                raise HistoryError(404, "所选轮次及之前没有训练记录")
            if last != at_step:
                cfg = read_config(path, last)
            if not cfg.get("runtime"):
                # Never attribute an old point to the writer holding the lock today.
                cfg = dict(cfg, runtime={"historical": True})
        device = device_for_run(cfg, path, scan)
        mapped = self.gpu_map.get(name) if unique or "/" in name else None
        if mapped is None and unique:
            mapped = self.gpu_map.get(path.name)
        if mapped is not None:
            # A display override is not evidence that the job ran on that GPU.
            device.update(label="GPU "+str(mapped), mapped=True)
        updated = rows[last].get("_wall_time") if last is not None else None
        if not updated and at_step is None:
            if reader.source == "JSONL":
                updated = _mtime(path/"metrics.jsonl")
            else:
                updated = max((_mtime(f) or 0 for d in (path, path/"tb") for f in d.glob(EVENTS+"*")), default=0)
        stamp = (reader.revision, len(rows), last, updated, reader.source, cfg)
        cached = None if archived else self.cache.get(path)
        if not cached or cached[0] != stamp:
            summary = summarize(rows, cfg, self.target)
            _json(summary)  # Isolate invalid metadata to this run.
            if not archived:
                self.cache[path] = stamp, summary
        else:
            summary = cached[1]
        status = "waiting"
        if at_step is not None:
            status = "point"
        elif last is not None:
            if summary["target"] and last >= summary["target"]:
                status = "done"
            elif not archived and updated and time.time()-updated <= self.stale_after:
                status = "fresh"
            else:
                status = "stale"
        return dict(summary, id=_key(path), name=name, device=device, source=reader.source,
                    warning=reader.warning, updated=updated, status=status)

    def _read_history(self, entry):
        run = self._read(entry.path, entry.name, entry.unique, object(), archived=True)
        if not run["history"]:
            raise HistoryError(422, "该实验没有可读取的训练曲线")
        return dict(run, running=False, writer_pid=None, activity="history")

    def _point(self, entry, at_step):
        args = entry.path, entry.name, entry.unique, object()
        # A resume may have switched between TensorBoard and JSONL. Reuse only
        # the intended source for this point, otherwise read it independently.
        enabled = read_config(entry.path, at_step).get("tensorboard")
        source = {True: "TensorBoard", False: "JSONL"}.get(enabled)
        with self._rows_lock:
            reader = self.readers.get(entry.path)
            if reader is not None and reader.rows and (not source or source == reader.source):
                return self._read(*args, archived=True, at_step=at_step, live_reader=reader)
        return self._read(*args, archived=True, at_step=at_step)

    def _detail(self, entry, at_step=None):
        if not self._history_slots.acquire(blocking=False):
            raise HistoryError(429, "正在加载其他历史实验，请稍后重试")
        try:
            # A request can only supply an opaque ID. Recheck even on a cache hit:
            # a directory may have been replaced or resumed after the last scan.
            path = entry.path
            if path.resolve(strict=True) != path or not path.is_dir():
                raise HistoryError(404, "历史目录不可用")
            updated = _last_activity(path, strict=True)
            if at_step is not None:
                run = self._point(entry, at_step)
                return dict(run, running=False, writer_pid=None, activity="history")
            if updated != entry.updated or local_writer(path, object()):
                raise HistoryError(409, "实验已有更新，请刷新列表")
            return self._summary_for(entry)
        except HistoryError:
            raise
        except FileNotFoundError:
            raise HistoryError(404, "历史日志不存在") from None
        except Exception as exc:
            logging.warning("Cannot load archived run %s: %s", entry.name, exc)
            raise HistoryError(422, "读取历史实验失败，请查看监控日志") from None
        finally:
            self._history_slots.release()

    def history(self, run_id=None):
        archive = self._published.archive
        if run_id is None:
            items = sorted(archive.items(), key=lambda pair: -pair[1].updated)
            return dict(entries=[dict(id=key, name=e.name, updated=e.updated) for key, e in items])
        if run_id not in archive:
            raise HistoryError(404, "历史实验已不存在或已转入当前列表")
        return dict(run=self._detail(archive[run_id]))

    def progress(self, run_id, at_step):
        state = self._published
        entry = state.current.get(run_id) or state.archive.get(run_id)
        if entry is None:
            raise HistoryError(404, "找不到指定实验")
        return dict(run=self._detail(entry, at_step))

    def snapshot(self, ids):
        state = self._published
        data, archive = state.data, state.archive
        if not ids:
            return data
        loaded = {run["id"] for run in data["runs"]}
        if any(key not in loaded and key not in archive for key in ids):
            raise HistoryError(404, "部分实验已不存在，请刷新列表")
        extra = [self._detail(archive[key]) for key in ids if key not in loaded]
        runs = data["runs"] + extra
        hidden = [e.name for key, e in archive.items() if key not in ids]
        return dict(data, runs=runs, compare_ids=ids, history_excluded=len(hidden),
                    bindings=device_bindings(runs, self.gpu_plan, data["scanning"], hidden))

    def scan(self):
        # Index live flock owners once per scan, even across quick manual refreshes.
        scan = object()
        found = discover(self.roots, scan=scan)
        for gone in set(self.readers)-set(found):
            with self._rows_lock:
                self.readers.pop(gone)
            self.cache.pop(gone, None)
        names = Counter(p.name for p in found)
        pending = set(found.values())
        cutoff = time.time() - self.recent_seconds
        archive, current = {}, {}
        runs = []
        for path, name in sorted(found.items(), key=lambda t: t[1]):
            pid = local_writer(path, scan)
            activity = "local" if pid else "recent"
            unique = names[path.name] == 1
            try:
                updated = _last_activity(path) if not pid else None
                if not pid and updated < cutoff:
                    if not self.include_history:
                        archive[_key(path)] = RunLocation(path, name, updated, unique)
                        with self._rows_lock:
                            self.readers.pop(path, None)
                        self.cache.pop(path, None)
                        continue
                    activity = "history"
                item = self._read(path, name, unique, scan)
            except Exception as exc:
                # One unavailable network mount / corrupt file need not disable the other cards.
                logging.warning("%s: %s", path, exc)
                item = dict(summarize({}, {}), name=name, id=_key(path), status="error",
                            source="—", device={"label": "—"}, updated=None,
                            warning="读取失败，请查看监控进程日志。")
            item.update(running=pid is not None, writer_pid=pid, activity=activity)
            current[item["id"]] = RunLocation(path, name, item["updated"], unique)
            pending.discard(name)
            runs.append(item)
            if self.data["scanning"]:
                report = self._report(list(runs), True, pending, len(archive))
                self._published = Published(report, archive.copy(), current.copy())
        # Publish a consistent pair in one operation. Requests never mutate either.
        report = self._report(runs, hidden_names=pending, excluded=len(archive))
        self._published = Published(report, archive, current)
        return self.data

    def watch(self, stop):
        while not stop.is_set():
            try:
                self.scan()
            except Exception:
                logging.exception("Dashboard scan failed")
                state = self._published
                data = dict(state.data, error="日志扫描失败，保留最近一次结果。")
                self._published = Published(data, state.archive, state.current)
            stop.wait(self.refresh)


def _selection(path, query):
    try:
        params = parse_qs(query, strict_parsing=True, keep_blank_values=True, max_num_fields=MAX_COMPARE)
    except ValueError:
        raise HistoryError(400, "请求格式有误或选择超过 8 个实验") from None
    ids = params.pop("run", [])
    if any(not re.fullmatch("[0-9a-f]{16}", key) for key in ids):
        raise HistoryError(400, "无效的实验 ID")
    step = None
    if path == "/api/progress":
        steps = params.pop("step", [])
        if len(ids) != 1 or len(steps) != 1 or not re.fullmatch("[0-9]{1,12}", steps[0]):
            raise HistoryError(400, "请指定一个实验和有效的训练轮次")
        step = int(steps[0])
    if params or (path == "/api/history" and len(ids) > 1):
        raise HistoryError(400, "请求参数有误")
    return list(dict.fromkeys(ids)), step


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, dashboard, **kwargs):
        self.dashboard = dashboard
        super().__init__(*args, **kwargs)

    def do_GET(self):
        request = urlsplit(self.path)
        path, status = request.path, 200
        if path == "/":
            body, mime = render_page(), "text/html"
        elif path == "/api/summary":
            body, mime = _json(self.dashboard.data), "application/json"
        elif path in ("/api/history", "/api/progress", "/snapshot.html"):
            mime = "application/json"
            try:
                ids, step = _selection(path, request.query)
                if path == "/api/history":
                    body = _json(self.dashboard.history(ids[0] if ids else None))
                elif path == "/api/progress":
                    body = _json(self.dashboard.progress(ids[0], step))
                else:
                    body, mime = render_page(self.dashboard.snapshot(ids)), "text/html"
            except HistoryError as exc:
                status, body = exc.status, _json(dict(error=str(exc)))
        else:
            self.send_error(404)
            return
        content = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; connect-src 'self'; img-src data:; frame-ancestors 'none'")
        if path == "/snapshot.html" and status == 200:
            self.send_header("Content-Disposition", 'attachment; filename="t1-monitor-'
                             + datetime.now().strftime("%Y%m%d-%H%M%S") + '.html"')
        self.end_headers()
        try:
            self.wfile.write(content)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *_):
        pass


def _gpu_assignments(parser, option, entries):
    assignments = {}
    for raw in entries:
        gpu, sep, name = raw.partition("=")
        index, at, uuid = gpu.partition("@")
        if not sep or not name or not index.isdecimal() or name in assignments:
            parser.error(f"Use one GPU=RUN mapping per run for {option}")
        if at and (option != "--gpu-plan" or not GPU_UUID.fullmatch(uuid)):
            parser.error("Only --gpu-plan accepts INDEX@GPU-UUID=RUN, with a complete GPU UUID")
        assignments[name] = gpu
    return assignments


def main(argv=None):
    p = argparse.ArgumentParser(prog="./t1.sh monitor", description=__doc__)
    p.add_argument("--logdir", action="extend", nargs="+", type=Path,
                   help="One or more parent directories, runs or tb folders (default: runs)")
    p.add_argument("--gpu-map", action="extend", nargs="+", default=[], metavar="GPU=RUN",
                   help="Optional overrides, e.g. --gpu-map 4=t1_bridge_waypoint_1024 6=t1_toys_velocity_1024")
    p.add_argument("--gpu-plan", action="extend", nargs="+", default=[], metavar="INDEX[@GPU-UUID]=RUN",
                   help="Compare recorded devices to a plan (e.g. 4=bridge or 4@GPU-<full UUID>=bridge). "
                        "Does not change device labels or launch jobs.")
    p.add_argument("--host", default="127.0.0.1", help="Listen address. No authentication; prefer SSH forwarding")
    p.add_argument("--port", type=int, default=6007)
    p.add_argument("--refresh", type=int, default=15, help="Rescan every N seconds")
    p.add_argument("--stale-after", type=int, default=180, help="Seconds without new events to flag as stale")
    p.add_argument("--include-history", action="store_true",
                   help="Load older runs too. By default keep local writers and logs or configurations "
                        "modified in the last 30 minutes (or --stale-after seconds if longer).")
    p.add_argument("--target", type=int, help="Fallback total iterations only when run configuration is missing")
    p.add_argument("--snapshot", type=Path, help="Export a self-contained HTML report and exit")
    args = p.parse_args(argv)
    if not 0 <= args.port <= 65535 or args.refresh < 1 or args.stale_after < 1 or (args.target is not None and args.target <= 0):
        p.error("Invalid port, refresh, stale-after or target")
    gpu_map = _gpu_assignments(p, "--gpu-map", args.gpu_map)
    gpu_plan = _gpu_assignments(p, "--gpu-plan", args.gpu_plan)
    dash = Dashboard(args.logdir or [Path("runs")], gpu_map, args.refresh, args.stale_after, args.target,
                     gpu_plan=gpu_plan, include_history=args.include_history)
    if args.snapshot:
        if args.snapshot.suffix.lower() != ".html":
            p.error("Snapshot file must end in .html")
        data = dash.scan()
        args.snapshot.parent.mkdir(parents=True, exist_ok=True)
        args.snapshot.write_text(render_page(data), encoding="utf-8")
        print(f"Saved {len(data['runs'])} runs to {args.snapshot}")
        return
    stop = threading.Event()
    with ThreadingHTTPServer((args.host, args.port), partial(Handler, dashboard=dash)) as server:
        threading.Thread(target=dash.watch, args=(stop,), daemon=True).start()
        print(f"T1 training dashboard  http://{args.host}:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()


if __name__ == "__main__":
    main()
