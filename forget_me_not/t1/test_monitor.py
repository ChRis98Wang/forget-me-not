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

    def old_run(self, name):
        folder = self.make_run(name, runtime={"pid": os.getpid()})
        (folder / "metrics.jsonl").write_text('{"iteration":1,"episodes":5,"successes":3}\n')
        for path in folder.iterdir():
            os.utime(path, (100, 100))
        return folder

    def test_history_skipped_before_read_and_reloaded_on_resume(self):
        old = self.old_run("old")
        (old / ".training.lock").touch()
        (old / "unrelated.pt").touch()
        dash = monitor.Dashboard([self.root])
        with patch.object(monitor, "RunReader") as reader, patch.object(monitor, "read_config") as config:
            first = dash.scan()
            self.assertEqual((first["runs"], first["history_excluded"], first["include_history"]), ([], 1, False))
            reader.assert_not_called()
            config.assert_not_called()
        out = self.root / "report.html"
        with redirect_stdout(StringIO()):
            monitor.main(["--logdir", str(self.root), "--snapshot", str(out), "--include-history"])
        self.assertIn('"activity":"history"', out.read_text())
        self.assertIn('"include_history":true', out.read_text())

        (old / "config_1.json").write_text('{"start":1,"end":99}')
        resumed, = dash.scan()["runs"]
        self.assertEqual((resumed["running"], resumed["activity"], resumed["status"]), (False, "recent", "stale"))
        self.assertIn(old, dash.readers)
        os.utime(old / "config_1.json", (100, 100))
        self.assertEqual(dash.scan()["runs"], [])
        self.assertNotIn(old, dash.readers)
        self.assertNotIn(old, dash.cache)

        (old / "tb").mkdir()
        (old / "tb" / "events.out.tfevents.new").touch()
        self.assertEqual(dash.scan()["history_excluded"], 0)
        with (old / "metrics.jsonl").open("a") as log:
            log.write('{"iteration":2,"episodes":8,"successes":4}\n')
        live, = dash.scan()["runs"]
        self.assertEqual((live["step"], live["running"], live["status"]), (2, False, "fresh"))

    def test_history_time_boundary_and_long_refresh_grace(self):
        self.old_run("trial")
        dash = monitor.Dashboard([self.root])
        with patch.object(monitor.time, "time", return_value=1900):
            self.assertEqual(dash.scan()["history_excluded"], 0)
        with patch.object(monitor.time, "time", return_value=1901):
            self.assertEqual(dash.scan()["history_excluded"], 1)
            long = monitor.Dashboard([self.root], stale_after=3600).scan()
        self.assertEqual(long["recent_seconds"], 3600)
        self.assertEqual(long["runs"][0]["status"], "fresh")

    def test_hidden_history_does_not_make_gpu_names_unique(self):
        self.make_run("active/bridge", device="cuda:0")
        self.old_run("old/bridge")
        self.old_run("old/toys")
        data = monitor.Dashboard([self.root], gpu_map={"bridge": "0"},
                                 gpu_plan={"bridge": "4", "toys": "6"}).scan()
        self.assertEqual(data["history_excluded"], 2)
        self.assertEqual(data["runs"][0]["device"]["label"], "cuda:0")
        self.assertEqual([b["issues"] for b in data["bindings"]], [[], ["ambiguous"], ["history"]])

    @unittest.skipUnless(Path("/proc/locks").is_file(), "Linux flock owner lookup")
    def test_live_same_user_lock_before_first_tick_and_after_release(self):
        import fcntl
        old = self.old_run("old")
        startup = self.root / "startup"
        startup.mkdir()
        dash = monitor.Dashboard([self.root])
        with (old / ".training.lock").open("a") as first, (startup / ".training.lock").open("a") as second:
            for lock in (first, second):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            tasks = dash.scan()["runs"]
            self.assertEqual([r["status"] for r in tasks], ["stale", "waiting"])
            for run in tasks:
                self.assertTrue(run["running"])
                self.assertEqual((run["writer_pid"], run["activity"]), (os.getpid(), "local"))
        self.assertEqual(dash.scan()["runs"], [])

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
            with patch.object(monitor.RunReader, "reload", side_effect=AssertionError("should reuse reader")):
                point = dash.progress(first["id"], 1)["run"]
                self.assertEqual((point["step"], point["updated"], point["source"]), (1, 1001., "TensorBoard"))
                self.assertEqual(point["windows"]["20"]["success_rate"], .4)
                self.assertEqual(dash.progress(first["id"], 3)["run"]["step"], 2)
                self.assertIn(3, dash.readers[run].rows)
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
        point = dash.progress(resumed["id"], 2)["run"]
        self.assertEqual((point["source"], point["step"], point["target"]), ("TensorBoard", 2, 10))
        self.assertEqual(dash.readers[run].source, "JSONL")

    def serve(self, dash):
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

        return get

    def test_lazy_history_and_selected_snapshot_leave_live_data_unchanged(self):
        old = self.old_run("archive<one>")
        self.old_run("unselected")
        finished = self.make_run("finished", end=12)
        (finished / "metrics.jsonl").write_text('{"iteration":12,"episodes":2,"successes":2}\n')
        dash = monitor.Dashboard([self.root])
        before = monitor._json(dash.scan())
        get = self.serve(dash)
        with patch.object(monitor, "RunReader", wraps=monitor.RunReader) as reader:
            entries = json.loads(get("/api/history")[1])["entries"]
            self.assertEqual([e["name"] for e in entries], ["archive<one>", "unselected"])
            self.assertEqual(set(entries[0]), {"id", "name", "updated"})
            self.assertEqual(entries[0]["updated"], 100)
            reader.assert_not_called()
            key = entries[0]["id"]
            self.assertEqual(key, monitor._key(old))
            single = json.loads(get("/api/history?run=" + key)[1])["run"]
            self.assertEqual((single["activity"], single["running"], single["step"]), ("history", False, 1))
            self.assertNotIn(key, get("/snapshot.html")[1])
            done = monitor._key(finished)
            response, page = get(f"/snapshot.html?run={key}&run={done}&run={key}")
            self.assertIn("attachment", response.getheader("Content-Disposition"))
            self.assertIn('"compare_ids":' + monitor._json([key, done]), page)
            self.assertIn(r'archive\u003cone>', page)
            self.assertNotIn("unselected", page)
            reader.assert_called_once_with(old)
        self.assertEqual(monitor._json(dash.data), before)
        self.assertEqual(set(dash.readers), {finished})
        self.assertEqual(set(dash.cache), {finished})
        (old / "metrics.jsonl").touch()
        get("/api/history?run=" + key, 409)
        dash.scan()
        get("/api/history?run=" + key, 404)
        self.assertIn(key, get("/api/summary")[1])

    def test_selected_progress_uses_last_available_iteration_and_its_config(self):
        folder = self.make_run("now", end=1000, num_envs=512, device="cuda:0",
                               runtime={"physical_device_hint": "6"})
        (folder / "config_530.json").write_text('{"end":50000,"num_envs":1024}')
        # The gap at the resume boundary must not leak any metrics or hardware metadata.
        records = [dict(iteration=i, successes=int(i > 510), episodes=1, level=1, reward=2)
                   for i in range(1, 531)]
        records.append(dict(iteration=540, successes=1000, episodes=1000, level=10, reward=99))
        (folder / "metrics.jsonl").write_text("".join(json.dumps(row)+"\n" for row in records))
        archived = self.old_run("archived")
        dash = monitor.Dashboard([self.root])
        now, = dash.scan()["runs"]
        self.assertEqual((now["target"], now["step"]), (50000, 540))
        get = self.serve(dash)
        url = "/api/progress?run=" + now["id"] + "&step="
        for step in (530, 535):
            pt = json.loads(get(url + str(step))[1])["run"]
            self.assertEqual((pt["step"], pt["history"][-1][0], pt["latest"]["level"]), (530, 530, 1))
            self.assertEqual(pt["cutoff"], dict(episodes=1, successes=1, level=1, reward=2, success_rate=1.))
            self.assertEqual((pt["status"], pt["running"], pt["updated"]), ("point", False, None))
            self.assertEqual((pt["num_envs"], pt["target"], pt["device"]["label"]), (512, 1000, "GPU 6"))
            for w in (20, 100, 500):
                summary = pt["windows"][str(w)]
                self.assertEqual((summary["success_rate"], summary["reward"]), (20/w, 2))
        get(url + "0", 404)
        for invalid in ("", "-1", "1.5", "1&step=2", "3&run=abcd", "9999999999999"):
            get(url + invalid, 400)
        archived_point = json.loads(get("/api/progress?step=3&run=" + monitor._key(archived))[1])["run"]
        self.assertEqual(archived_point["step"], 1)
        self.assertEqual(dash.data["runs"][0]["latest"]["level"], 10)
        self.assertEqual(max(dash.readers[folder].rows), 540)
        self.assertNotIn(archived, dash.readers)

    def test_history_selection_validation_and_concurrency_limit(self):
        folder = self.old_run("history")
        dash = monitor.Dashboard([self.root])
        dash.scan()
        get = self.serve(dash)
        key = monitor._key(folder)
        url = "/api/history?run=" + key
        for path in ("/api/history?run=../../metrics.jsonl", "/api/history?file=abc",
                     url + "&run=" + key, "/snapshot.html?" + "&".join(["run="+key] * 9)):
            response, body = get(path, 400)
            self.assertNotIn(str(folder), body)
            self.assertTrue(json.loads(body)["error"])
            self.assertIsNone(response.getheader("Content-Disposition"))
        for path in ("/api/history", "/snapshot.html", "/api/progress?step=1"):
            get(path + ("&" if "?" in path else "?") + "run=0123456789abcdef", 404)
        with dash._history_slots, dash._history_slots:
            get(url, 429)
            get("/api/progress?step=2&run=" + key, 429)
            get("/api/summary")
        with patch.object(monitor.RunReader, "reload", side_effect=OSError(str(folder))), self.assertLogs():
            self.assertNotIn(str(folder), get(url, 422)[1])
        get(url)
        # Revalidate on cache hits, including a replaced directory and a symlinked log.
        moved = self.root / "moved"
        folder.rename(moved)
        folder.symlink_to(moved, target_is_directory=True)
        get(url, 404)
        get("/api/progress?step=2&run=" + key, 404)
        folder.unlink()
        moved.rename(folder)
        (folder / "metrics.jsonl").unlink()
        (folder / "metrics.jsonl").symlink_to(folder / "config_0.json")
        get(url, 404)

    def test_http_and_standalone_snapshot(self):
        name = "测试<run>"
        folder = self.make_run(name, runtime={"host": "</script><script>alert(8123)</script>"},
                               private_path="/never/show/this")
        (folder / "metrics.jsonl").write_text('{"iteration":8,"episodes":3,"successes":2}\n')
        dash = monitor.Dashboard([self.root])
        dash.scan()
        get = self.serve(dash)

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
