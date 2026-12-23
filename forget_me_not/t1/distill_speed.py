"""Per-scene inference graphs and optional sampling diagnostics for Toy students."""
import time

import torch


def _clone(x):
    if isinstance(x, dict):
        return {key: _clone(value) for key, value in x.items()}
    if isinstance(x, tuple):
        return tuple(_clone(item) for item in x)
    return x.clone(memory_format=torch.contiguous_format)


def _copy(dst, src):
    if isinstance(dst, tuple):
        for to, value in zip(dst, src, strict=True):
            _copy(to, value)
    else:
        if dst.shape != src.shape or dst.dtype != src.dtype or dst.device != src.device:
            raise ValueError("Teacher input changed inside a scene")
        dst.copy_(src)


class StaticGraph:
    """One deterministic, frozen teacher operation on the Lab Torch/Warp stream.

    Construct a new instance for every map. Keep camera randomness, the physics
    step, resets, control-authority draws and all optimizer work outside capture.
    Inputs must include every mutable tensor used by the operation.
    """

    def __init__(self):
        self.warm = self.replays = 0
        self.graph = None

    @torch.no_grad()
    def run(self, fn, *inputs):
        if self.warm < 3:
            result = fn(*inputs)
            self.warm += 1
            return result
        first = self.graph is None
        if first:
            stream = torch.cuda.current_stream()
            if stream == torch.cuda.default_stream():
                raise RuntimeError("Run teacher graphs on the Lab side stream")
            reference = fn(*inputs)
            self.inputs = _clone(inputs)
            fn(*self.inputs)  # warm any kernels specific to the contiguous layout
            self.graph = torch.cuda.CUDAGraph()
            try:
                with torch.cuda.graph(self.graph, stream=stream, capture_error_mode="thread_local"):
                    self.outputs = fn(*self.inputs)
            except RuntimeError as exc:
                # An invalidated capture may poison the CUDA RNG even for a
                # deterministic graph. Never retry in this process.
                raise RuntimeError("Teacher capture failed. Restart with --no-teacher-graph") from exc
        else:
            _copy(self.inputs, inputs)
            if self.replays == 1:
                reference = fn(*inputs)
        self.graph.replay()
        self.replays += 1
        if self.replays <= 2:
            torch.testing.assert_close(self.outputs, reference, rtol=1.e-5, atol=1.e-6)
        # Rollout rows and the current foot lock outlive the next replay.
        return _clone(self.outputs)


class SampleClock:
    """Collect stream intervals without a host wait per tick. Read after the update."""

    def __init__(self, device):
        self.cuda = torch.device(device).type == "cuda"
        self.intervals = []
        self.previous = self._stamp()

    def _stamp(self):
        if not self.cuda:
            return time.perf_counter()
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def end(self, stage):
        now = self._stamp()
        self.intervals.append((stage, self.previous, now))
        self.previous = now

    def seconds(self):
        totals = {}
        for stage, start, end in self.intervals:
            key = f"sample_{stage}_s"
            duration = start.elapsed_time(end) * .001 if self.cuda else end - start
            totals[key] = totals.get(key, 0.) + duration
        return {key: round(seconds, 6) for key, seconds in totals.items()}
