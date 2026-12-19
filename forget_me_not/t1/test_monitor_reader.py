"""Regression coverage for live, resumed and damaged training logs."""
import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .monitor_reader import RunReader


_HAS_TB = importlib.util.find_spec("tensorboard") is not None


class ReaderTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.log = self.folder / "metrics.jsonl"
        self.reader = RunReader(self.folder)

    def test_json_tail_truncation_and_replacement(self):
        r = self.reader
        r.reload()
        self.assertEqual((r.source, r.rows), ("—", {}))
        self.log.write_text('{"iteration":1,"episodes":8,"extra":null,"bad":NaN}\n'
                            'not-json\n{"iteration":2,"episodes":')
        r.reload()
        self.assertEqual(r.source, "JSONL")
        self.assertEqual(r.rows, {1: {"episodes": 8}})
        self.assertTrue(r.warning)
        with self.log.open("a") as f:
            f.write('10}\n{"iteration":2,"episodes":9}\n')
        r.reload()
        self.assertEqual(r.rows[2], {"episodes": 9})
        self.log.write_text('{"iteration":1,"reward":2}\n')
        r.reload()
        self.assertEqual(r.rows, {1: {"reward": 2}})
        self.assertIsNone(r.warning)
        replacement = self.folder / "tmp"
        replacement.write_text('{"iteration":30,"episodes":1,"successes":0}\n')
        replacement.replace(self.log)
        r.reload()
        self.assertEqual(r.rows, {30: {"episodes": 1, "successes": 0}})
        self.log.unlink()
        r.reload()
        self.assertEqual((r.source, r.rows), ("—", {}))

    @unittest.skipUnless(_HAS_TB, "Requires TensorBoard")
    def test_source_switch_on_json_only_resume(self):
        from torch.utils.tensorboard import SummaryWriter

        r = self.reader
        with SummaryWriter(str(self.folder / "tb")) as writer:
            writer.add_scalar("episodes", 3, 1)
        r.reload(prefer_json=True)
        self.assertEqual(r.source, "TensorBoard")
        revision = r.revision
        r.reload()
        self.assertEqual(revision, r.revision)
        self.log.write_text('{"iteration":2,"episodes":7}')  # complete object without LF
        r.reload(prefer_json=True)
        self.assertGreater(r.revision, revision)
        self.assertEqual((r.source, r.rows), ("JSONL", {2: {"episodes": 7}}))
        revision = r.revision
        r.reload(prefer_json=True)
        self.assertEqual(revision, r.revision)
        with self.log.open("a") as f:
            f.write('\n{"iteration":3,"episodes":1}\n')
        r.reload(prefer_json=True)
        self.assertEqual(set(r.rows), {2, 3})
        self.assertGreater(r.revision, revision)
        revision = r.revision
        r.reload()
        self.assertEqual(r.source, "TensorBoard")
        self.assertEqual(set(r.rows), {1})
        self.assertGreater(r.revision, revision)
        r.reload(prefer_json=True)
        self.log.unlink()
        r.reload(prefer_json=True)
        self.assertEqual(r.source, "TensorBoard")
        self.assertEqual(set(r.rows), {1})

    @unittest.skipUnless(_HAS_TB, "Requires TensorBoard")
    def test_real_torch_writer_live_scalars_and_resume(self):
        from torch.utils.tensorboard import SummaryWriter

        tb = self.folder / "tb"
        r = self.reader
        self.log.write_text(json.dumps(dict(iteration=99, reward=42))+"\n")
        r.reload()
        self.assertEqual(r.source, "JSONL")
        with SummaryWriter(str(tb)) as writer:
            writer.flush()
            r.reload()
            self.assertEqual(r.source, "JSONL")  # Header without usable samples.
            writer.add_scalar("episodes", 6., 1, walltime=125.)
            writer.add_scalar("successes", 5., 1, walltime=126., new_style=True)
            writer.add_scalar("bad", float("inf"), 1)
            writer.add_text("name", "demo", 1)
            writer.flush()
            r.reload()
            self.assertEqual(r.source, "TensorBoard")
            self.assertEqual(r.rows, {1: {"episodes": 6., "successes": 5., "_wall_time": 126.}})
            writer.add_scalar("successes", 4., 1)
            writer.add_scalar("reward", 8., 2)
            writer.add_scalar("reward", 9., 3)
            writer.flush()
            r.reload()
            self.assertEqual(r.rows[1]["successes"], 4.)
            self.assertEqual(set(r.rows), {1, 2, 3})
            offset = r._offset
            r.reload()
            self.assertEqual(r._offset, offset)
        with SummaryWriter(str(tb), purge_step=2) as writer:
            writer.add_scalar("level", 0., 2)
        r.reload()
        self.assertEqual(set(r.rows), {1, 2})
        self.assertNotIn("reward", r.rows[2])
        self.assertEqual(r.rows[2]["level"], 0.)
        fresh = RunReader(tb)
        fresh.reload()
        self.assertEqual(r.rows, fresh.rows)
        self.assertIsNone(r.warning)

    @unittest.skipUnless(_HAS_TB, "Requires TensorBoard")
    def test_torn_record_corruption_and_rotation(self):
        from tensorboard.compat.proto import event_pb2, summary_pb2
        from tensorboard.summary.writer.record_writer import RecordWriter
        import io

        def record(i):
            event = event_pb2.Event(step=i, wall_time=100+i, summary=summary_pb2.Summary(
                value=[summary_pb2.Summary.Value(tag="episodes", simple_value=i)]))
            b = io.BytesIO()
            RecordWriter(b).write(event.SerializeToString())
            return b.getvalue()

        r = self.reader
        path = self.folder / "events.out.tfevents.001"
        path.write_bytes(record(1)+record(2)[:-2])
        r.reload()
        self.assertEqual(set(r.rows), {1})
        with path.open("ab") as f:
            f.write(record(2)[-2:])
            bad = bytearray(record(3))
            bad[-1] ^= 1
            f.write(bad)
            f.write(record(4))
        r.reload()
        self.assertEqual(set(r.rows), {1, 2, 4})
        self.assertTrue(r.warning)
        newer = path.with_suffix(".002")
        newer.write_bytes(record(5))
        r.reload()
        self.assertEqual(set(r.rows), {1, 2, 4, 5})
        revision = r.revision
        path.write_bytes(record(9))
        r.reload()
        self.assertEqual(set(r.rows), {9, 5})
        self.assertGreater(r.revision, revision)
        path.unlink()
        newer.unlink()
        r.reload()
        self.assertEqual((r.source, r.rows), ("—", {}))
