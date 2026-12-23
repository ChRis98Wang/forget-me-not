"""Occasional rollout timing without introducing per-stage device barriers."""
from collections import defaultdict
import time

import torch


class PhaseTimer:
    """Measure intervals on the current stream, including CPU submission gaps."""

    def __init__(self, device):
        self.stream = torch.cuda.current_stream(device) if torch.device(device).type == "cuda" else None
        self.marks = []
        self.mark(None)

    def mark(self, name):
        if self.stream is None:
            tick = time.perf_counter()
        else:
            tick = torch.cuda.Event(enable_timing=True)
            tick.record(self.stream)
        self.marks.append((name, tick))

    def seconds(self):
        # Called after the existing end-of-collection barrier.
        out = defaultdict(float)
        for (_, begin), (name, end) in zip(self.marks, self.marks[1:]):
            out["stage_" + name + "_s"] += (end - begin if self.stream is None
                                            else begin.elapsed_time(end) / 1000.)
        return dict(out)
