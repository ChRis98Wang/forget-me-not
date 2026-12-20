"""MJWarp collision scratch and per-world overflow policy for the T1 trainer."""
from contextlib import contextmanager
import json
import sys
from threading import RLock

import numpy as np


EPA_EDGES = 64
_workspace_lock = RLock()


@contextmanager
def epa_workspace(convex):
    """MJWarp 4.1 allocates the horizon in prepare_convex_context on the host.

    The pinned solver has no public width option. Scope the allocation override
    to the eager step or graph capture, never edit the installed package. A
    different allocator can still use the per-world EPA fault handling below.
    """
    with _workspace_lock:
        previous = getattr(convex, "MJ_MAX_EPAHORIZON", None)
        if previous is None or previous >= EPA_EDGES:
            yield
            return
        convex.MJ_MAX_EPAHORIZON = EPA_EDGES
        try:
            yield
        finally:
            convex.MJ_MAX_EPAHORIZON = previous


class OverflowPolicy:
    def __init__(self, kind):
        self.kind = kind
        self.limits = kind.ITERATIONS | kind.LS_ITERATIONS
        # EPA stops without a valid contact for this collision pair. Treat
        # its world as failed even when the resulting state is still finite.
        self.local = int(kind.BADQACC | kind.EPA_HORIZON)
        # Use an integer complement so new, unknown flags also fail closed.
        self.fatal = ~(self.local | int(self.limits))

    def masks(self, history):
        """history[substep, world] keeps transient flags across Newton steps."""
        epa = (history & int(self.kind.EPA_HORIZON)).ne(0).any(0)
        fatal = (history & self.fatal).ne(0).any(0)
        return epa, fatal

    def report(self, history, bad, fatal, iteration, tick, log_path):
        """Called only on faults. Keep the normal rollout free of extra host syncs."""
        ids = np.flatnonzero(bad | fatal)
        bits = history[:, ids].cpu().numpy() & ~int(self.limits)
        details = []
        for env, column in zip(ids.tolist(), bits.T):
            flags = int(np.bitwise_or.reduce(column))
            steps = np.flatnonzero(column)
            details.append(dict(env=env, bits=flags, flags=self.kind(flags).name if flags else None,
                                first_substep=int(steps[0]) if len(steps) else None))
        event = dict(iteration=iteration, tick=tick, envs=ids.tolist(), fatal=bool(fatal.any()),
                     details=details)
        line = json.dumps(event)
        print("Newton numeric fault", line, file=sys.stderr, flush=True)
        if log_path is not None:
            with log_path.open("a") as log:
                print(line, file=log)
        if event["fatal"]:
            reason = int(np.bitwise_or.reduce(bits.ravel())) & self.fatal
            raise RuntimeError(f"Newton MJWarp buffer overflow: {self.kind(reason).name} "
                               f"(bits={reason}, iteration={iteration}, tick={tick}, "
                               f"worlds={int(fatal.sum())}). Aborting this rollout.")
