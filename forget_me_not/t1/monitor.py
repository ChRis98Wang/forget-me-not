"""Read-only T1 monitoring dashboard. Run ./t1.sh monitor --help."""
import argparse
from datetime import datetime
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import urlsplit

from .monitor_device import GPU_UUID, device_bindings, device_for_run
from .monitor_reader import RunReader
from .monitor_stats import summarize

PAGE = Path(__file__).with_name("monitor.html")
CONFIG = re.compile(r"config_(\d+)\.json$")
EVENTS = "events.out.tfevents."


def discover(roots):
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


def read_config(path):
    options = sorted(((int(m[1]), p) for p in path.glob("config_*.json")
                      if (m := CONFIG.fullmatch(p.name))), reverse=True)
    for _, filename in options:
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


def _json(data):
    return json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _key(path):
    import hashlib
    return hashlib.sha256(os.fsencode(path)).hexdigest()[:16]


def render_page(snapshot=None):
    raw = "null" if snapshot is None else _json(snapshot).replace("<", r"\u003c")
    return PAGE.read_text(encoding="utf-8").replace("/*BOOT_DATA*/null", raw, 1)


class Dashboard:
    def __init__(self, roots, gpu_map=None, refresh=15, stale_after=180, target=None, gpu_plan=None):
        self.roots = roots
        self.gpu_map = gpu_map or {}
        self.gpu_plan = gpu_plan or {}
        self.refresh, self.stale_after, self.target = refresh, stale_after, target
        self.readers = {}
        self.cache = {}
        self.data = self._report([], True)

    def _report(self, runs, scanning=False):
        return dict(runs=runs, gpu_plan=self.gpu_plan, bindings=device_bindings(runs, self.gpu_plan, scanning),
                    generated=time.time(), scanning=scanning, refresh=self.refresh, stale_after=self.stale_after)

    def _read(self, path, name, unique):
        if path not in self.readers:
            self.readers[path] = RunReader(path)
        reader = self.readers[path]
        cfg = read_config(path)
        reader.reload(prefer_json=cfg.get("tensorboard") is False)
        device = device_for_run(cfg, path)
        mapped = self.gpu_map.get(name)
        if mapped is None and unique:
            mapped = self.gpu_map.get(path.name)
        if mapped is not None:
            # A display override is not evidence that the job ran on that GPU.
            device.update(label="GPU "+str(mapped), mapped=True)
        rows = reader.rows
        last = max(rows, default=None)
        # T1 writes many individual scalar records. Never combine the new
        # reward with counters from the preceding iteration mid-flush.
        if reader.source == "TensorBoard" and last is not None and "samples_per_s" not in rows[last]:
            previous = max((s for s in rows if s < last), default=None)
            if previous is not None and "samples_per_s" in rows[previous]:
                rows = rows.copy()
                del rows[last]
                last = previous
        updated = rows[last].get("_wall_time") if last is not None else None
        if not updated:
            if reader.source == "JSONL":
                updated = _mtime(path/"metrics.jsonl")
            else:
                updated = max((_mtime(f) or 0 for d in (path, path/"tb") for f in d.glob(EVENTS+"*")), default=0)
        stamp = (reader.revision, len(rows), last, updated, reader.source, cfg)
        cached = self.cache.get(path)
        if not cached or cached[0] != stamp:
            summary = summarize(rows, cfg, self.target)
            _json(summary)  # Isolate invalid metadata to this run.
            self.cache[path] = stamp, summary
        else:
            summary = cached[1]
        status = "waiting"
        if last is not None:
            if summary["target"] and last >= summary["target"]:
                status = "done"
            elif updated and time.time()-updated <= self.stale_after:
                status = "fresh"
            else:
                status = "stale"
        return dict(summary, id=_key(path), name=name, device=device, source=reader.source,
                    warning=reader.warning, updated=updated, status=status)

    def scan(self):
        found = discover(self.roots)
        for gone in set(self.readers)-set(found):
            self.readers.pop(gone)
            self.cache.pop(gone, None)
        names = [p.name for p in found]
        runs = []
        for path, name in sorted(found.items(), key=lambda t: t[1]):
            try:
                item = self._read(path, name, names.count(path.name) == 1)
            except Exception as exc:
                # One unavailable network mount / corrupt file need not disable the other cards.
                logging.warning("%s: %s", path, exc)
                item = dict(summarize({}, {}), name=name, id=_key(path), status="error",
                            source="—", device={"label": "—"}, updated=None,
                            warning="读取失败，请查看监控进程日志。")
            runs.append(item)
            if self.data["scanning"]:
                self.data = self._report(list(runs), True)
        self.data = self._report(runs)
        return self.data

    def watch(self, stop):
        while not stop.is_set():
            try:
                self.scan()
            except Exception:
                logging.exception("Dashboard scan failed")
                self.data = dict(self.data, error="日志扫描失败，保留最近一次结果。")
            stop.wait(self.refresh)


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, dashboard, **kwargs):
        self.dashboard = dashboard
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = urlsplit(self.path).path
        if path == "/":
            body, mime = render_page(), "text/html"
        elif path == "/api/summary":
            body, mime = _json(self.dashboard.data), "application/json"
        elif path == "/snapshot.html":
            body, mime = render_page(self.dashboard.data), "text/html"
        else:
            self.send_error(404)
            return
        content = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", mime+"; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'none'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; connect-src 'self'; img-src data:; frame-ancestors 'none'")
        if path == "/snapshot.html":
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
    p.add_argument("--target", type=int, help="Fallback total iterations only when run configuration is missing")
    p.add_argument("--snapshot", type=Path, help="Export a self-contained HTML report and exit")
    args = p.parse_args(argv)
    if not 0 <= args.port <= 65535 or args.refresh < 1 or args.stale_after < 1 or (args.target is not None and args.target <= 0):
        p.error("Invalid port, refresh, stale-after or target")
    gpu_map = _gpu_assignments(p, "--gpu-map", args.gpu_map)
    gpu_plan = _gpu_assignments(p, "--gpu-plan", args.gpu_plan)
    dash = Dashboard(args.logdir or [Path("runs")], gpu_map, args.refresh, args.stale_after, args.target,
                     gpu_plan=gpu_plan)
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
