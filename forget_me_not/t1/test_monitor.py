"""Integration tests for read-only, multi-run T1 monitoring."""
from contextlib import redirect_stderr, redirect_stdout
from functools import partial
from http.client import HTTPConnection
import importlib.util
from io import StringIO
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from . import monitor
from .monitor_stats import summarize


class SummaryTests(unittest.TestCase):
    def test_weighted_success_and_toy_gates(self):
        rows = {
            80: dict(episodes=4, successes=2),
            81: dict(episodes=1, successes=1, arrivals=1, gentle_arrivals=1, return_rate=1.,
                     collect_s=8, update_s=4, toy_peak_n=150),
            98: dict(episodes=9, successes=2, arrivals=7, gentle_arrivals=4, return_rate=8/9,
                     collect_s=10, update_s=4, toy_peak_n=12, timeouts=2, timeout_back=2),
            99: dict(episodes=0, level=4, promotion_threshold=.65, promotion_streak=1,
                     window_episodes=123, window_wins=100, last_window_rate=.71),
            # A split write has begun another level update but has no success counter yet.
            100: dict(episodes=2, level=5, window_episodes=0),
        }
        cfg = dict(start=50, iterations=200, course=dict(challenge="toys", window=2048),
                   env=dict(command_mode="velocity", stair_velocity=True, speed=.2))
        run = summarize(rows, cfg, 50000)
        self.assertEqual((run["terrain"], run["mode"], run["target"]), ("toys", "direct", 250))
        self.assertEqual((run["seconds_per_step"], run["course_size"]), (13., 2048))
        self.assertEqual(run["latest"]["level"], 4)
        self.assertEqual(run["latest"]["window_episodes"], 123)
        self.assertEqual(run["latest"]["promotion_streak"], 1)
        self.assertEqual(run["latest"]["last_window_rate"], .71)
        recent = run["windows"]["20"]
        self.assertEqual((recent["episodes"], recent["successes"]), (10, 3))
        self.assertAlmostEqual(recent["success_rate"], .3)
        self.assertAlmostEqual(recent["delta"], -.2)
        self.assertEqual((recent["arrival_rate"], recent["dirty_arrivals"]), (.8, 5))
        self.assertEqual((recent["gentle_rate"], recent["return_rate"]), (.5, .9))
        self.assertEqual((recent["toy_peak_n"], recent["timeout_back"]), (150, 2))
        self.assertAlmostEqual(run["windows"]["100"]["success_rate"], 5/14)

    def test_history_windows_use_step_numbers_and_all_episode_counts(self):
        rows = {i: dict(episodes=10, successes=i % 10, reward=.1*i) for i in range(1, 1001)}
        rows[1001] = dict(episodes=90, success_rate=1.)
        summary = summarize(rows, {})
        history = summary["history"]
        self.assertLess(len(history), 250)
        self.assertEqual((history[0][0], history[-1][0]), (1, 1001))
        for i, width in enumerate((20, 100, 500), 1):
            expected = (90 + sum(k % 10 for k in range(1002-width, 1001)))/(90 + (width-1)*10)
            self.assertAlmostEqual(summary["windows"][str(width)]["success_rate"], expected)
            self.assertAlmostEqual(history[-1][i], expected)
        sparse = summarize({1: dict(episodes=5, successes=2), 25: dict(episodes=0)}, {})
        self.assertIsNone(sparse["windows"]["20"]["success_rate"])
        self.assertEqual(sparse["windows"]["100"]["success_rate"], .4)
        self.assertIsNone(sparse["windows"]["100"]["delta"])


class MonitorTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make_run(self, name, **cfg):
        folder = self.root / name
        folder.mkdir(parents=True)
        (folder / "config_0.json").write_text(json.dumps(cfg))
        return folder

    def test_multiple_roots_and_config_order(self):
        folder = self.make_run("one/bridge", end=1)
        tb = folder / "tb"
        tb.mkdir()
        (tb / "events.out.tfevents.1").touch()
        (folder / "config_9.json").write_text('{"end": 9}')
        (folder / "config_10.json").write_text('{"end": 100}')
        (folder / "config_100.json").write_text('{"end":')
        (folder / "config_999.json").symlink_to(folder / "config_0.json")
        self.assertEqual(monitor.read_config(folder), {"end": 100})
        other = self.make_run("two/bridge", end=200)
        (self.root / "one" / "link").symlink_to(other)
        self.assertEqual(set(monitor.discover([tb])), {folder})
        roots = [self.root / "one", self.root / "two", self.root / "absent"]
        self.assertEqual(set(monitor.discover(roots + [tb])), {folder, other})
        dash = monitor.Dashboard(roots, gpu_map={"bridge": "2", "one/bridge": "7"})
        runs = {r["name"]: r for r in dash.scan()["runs"]}
        self.assertEqual(runs["one/bridge"]["device"]["label"], "GPU 7")
        self.assertNotEqual(runs["two/bridge"]["device"]["label"], "GPU 2")
        self.assertNotEqual(runs["one/bridge"]["id"], runs["two/bridge"]["id"])

    def test_same_root_names_get_independent_gpu_labels(self):
        a = self.make_run("first/runs/bridge")
        b = self.make_run("second/runs/bridge")
        roots = [a.parent, b.parent]
        mapping = {"first/runs/bridge": "6", "second/runs/bridge": "7"}
        runs = monitor.Dashboard(roots, gpu_map=mapping).scan()["runs"]
        self.assertEqual({r["name"]: r["device"]["label"] for r in runs},
                         {name: "GPU "+card for name, card in mapping.items()})

    def test_plan_and_map_preserve_original_device_in_snapshot(self):
        self.make_run("bridge", device="cuda:0", runtime=dict(physical_device_hint="4", cuda_visible_devices="4"))
        self.make_run("toys", device="cuda:0", runtime=dict(host="node"))
        self.assertEqual(monitor.Dashboard([self.root]).scan()["gpu_plan"], {})
        expected = "7@GPU-12345678-1234-abcd-abcd-123456789abc"
        plan = {"bridge": expected, "toys": "6", "missing": "0"}
        dashboard = monitor.Dashboard([self.root], gpu_plan=plan)
        self.assertEqual(dashboard.data["gpu_plan"], plan)
        self.assertEqual(dashboard.data["bindings"][0]["issues"], ["scanning"])
        self.assertEqual([r["device"]["label"] for r in dashboard.scan()["runs"]], ["GPU 4", "cuda:0"])
        out = self.root / "plan.html"
        with redirect_stdout(StringIO()):
            monitor.main(["--logdir", str(self.root), "--snapshot", str(out), "--gpu-plan", expected + "=bridge",
                          "6=toys", "--gpu-plan", "0=missing", "--gpu-map", "2=bridge", "6=toys"])
        page = out.read_text(encoding="utf-8")
        self.assertIn('"gpu_plan":' + monitor._json(plan), page)
        self.assertIn('"bindings":[', page)
        self.assertIn('"issues":["uuid_unknown","waiting","label_conflict"]', page)
        self.assertIn('"issues":["missing"]', page)
        self.assertIn('"recorded":"GPU 4"', page)
        self.assertIn('"label":"GPU 2"', page)
        self.assertIn('"mapped":true', page)
        self.assertIn('"recorded":null', page)
        for options in (["--gpu-plan", "7=bridge", "4=bridge"], ["--gpu-plan", "0="], ["--gpu-plan", "gpu=toys"],
                        ["--gpu-plan", "7@GPU-abcd=bridge"], ["--gpu-map", expected + "=bridge"]):
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as exc:
                monitor.main([*options, "--snapshot", str(out)])
            self.assertEqual(exc.exception.code, 2)

    def test_refresh_status_and_partial_json(self):
        a = self.make_run("toys", device="cuda:0", challenge="toys", end=3)
        b = self.make_run("bridge", challenge="bridge", command_mode="waypoint")
        dash = monitor.Dashboard([self.root], gpu_map={"toys": "6"}, target=50000, stale_after=30)
        log = a / "metrics.jsonl"
        log.write_text('{"iteration":1,"episodes":5,"successes":3}\n{"iteration":2,')
        os.utime(log, (100, 100))
        with patch.object(monitor.time, "time", return_value=125):
            first = {r["name"]: r for r in dash.scan()["runs"]}
        self.assertEqual((first["toys"]["step"], first["toys"]["status"]), (1, "fresh"))
        self.assertEqual(first["toys"]["device"]["label"], "GPU 6")
        self.assertEqual(first["bridge"]["target"], 50000)
        self.assertEqual(first["bridge"]["mode"], "waypoint")
        self.assertEqual(first["bridge"]["status"], "waiting")
        with patch.object(monitor.time, "time", return_value=135):
            self.assertEqual(next(r["status"] for r in dash.scan()["runs"] if r["name"] == "toys"), "stale")
        with log.open("a") as f:
            f.write('"episodes":3,"successes":1}\n{"iteration":3,"episodes":0}\n')
        shutil.rmtree(b)
        last, = dash.scan()["runs"]
        self.assertEqual((last["step"], last["status"], last["source"]), (3, "done", "JSONL"))
        self.assertEqual(last["windows"]["100"]["success_rate"], .5)
        self.assertEqual(first["toys"]["id"], last["id"])

    @unittest.skipUnless(importlib.util.find_spec("tensorboard"), "Requires TensorBoard")
    def test_live_tensorboard_priority_and_same_step_resume(self):
        from torch.utils.tensorboard import SummaryWriter

        run = self.make_run("bridge", device="cuda:0", runtime={"physical_device_hint": "7"},
                            challenge="bridge", end=10, tensorboard=True)
        (run / "metrics.jsonl").write_text('{"iteration":9,"episodes":50,"successes":48}\n')
        dash = monitor.Dashboard([self.root])

        def scalar_tick(writer, step, wins):
            for key, value in dict(episodes=5, successes=wins, samples_per_s=5200).items():
                writer.add_scalar(key, value, step, walltime=1000. + step)
            writer.flush()

        with SummaryWriter(str(run / "tb")) as writer:
            scalar_tick(writer, 1, 2)
            scalar_tick(writer, 2, 3)
            writer.add_scalar("episodes", 7, 3)  # Partial third step, still waiting for samples_per_s.
            writer.flush()
            first, = dash.scan()["runs"]
        self.assertEqual((first["device"]["label"], first["source"]), ("GPU 7", "TensorBoard"))
        self.assertEqual((first["step"], first["windows"]["20"]["success_rate"]), (2, .5))
        self.assertEqual(first["status"], "stale")
        with SummaryWriter(str(run / "tb"), purge_step=1) as writer:
            scalar_tick(writer, 1, 1)
            scalar_tick(writer, 2, 3)
            last, = dash.scan()["runs"]
        self.assertEqual(last["windows"]["20"]["success_rate"], .4)
        (run / "config_2.json").write_text('{"tensorboard":false,"end":1000}')
        resumed, = dash.scan()["runs"]
        self.assertEqual((resumed["source"], resumed["step"], resumed["target"]), ("JSONL", 9, 1000))

    def test_http_and_standalone_snapshot(self):
        name = "测试<run>"
        folder = self.make_run(name, runtime={"host": "</script><script>alert(8123)</script>"},
                               private_path="/never/show/this")
        (folder / "metrics.jsonl").write_text('{"iteration":8,"episodes":3,"successes":2}\n')
        dash = monitor.Dashboard([self.root])
        dash.scan()
        server = monitor.ThreadingHTTPServer(("127.0.0.1", 0), partial(monitor.Handler, dashboard=dash))
        self.addCleanup(server.server_close)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        thread.start()
        self.addCleanup(thread.join, 2)
        self.addCleanup(server.shutdown)
        conn = HTTPConnection(*server.server_address, timeout=5)
        self.addCleanup(conn.close)

        def get(path, expected=200):
            conn.request("GET", path)
            response = conn.getresponse()
            body = response.read().decode()
            self.assertEqual(response.status, expected)
            return response, body

        response, raw = get("/api/summary")
        self.assertEqual(response.getheader("Cache-Control"), "no-store")
        self.assertEqual(json.loads(raw)["runs"][0]["name"], name)
        self.assertEqual(json.loads(raw)["bindings"][0]["id"], json.loads(raw)["runs"][0]["id"])
        self.assertNotIn("/never/show/this", raw)
        self.assertNotIn(str(self.root), raw)
        for path in ("/config_0.json", "/metrics.jsonl", "/../monitor.py"):
            get(path, 404)
        self.assertNotIn(name, get("/")[1])
        response, page = get("/snapshot.html")
        self.assertIn("attachment", response.getheader("Content-Disposition"))
        self.assertIn(r"\u003c/script>\u003cscript>alert(8123)", page)
        self.assertNotIn("</script><script>alert(8123)", page)
        out = self.root / "reports" / "t1.html"
        with redirect_stdout(StringIO()):
            monitor.main(["--logdir", str(folder), "--snapshot", str(out), "--gpu-map", "3="+name])
        self.assertIn("GPU 3", out.read_text(encoding="utf-8"))
