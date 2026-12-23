"""T1 Newton substep operations. Testable independently of the Isaac Lab runtime."""
import numpy as np
import torch
import warp as wp

from . import challenges, domain


@wp.kernel(enable_backward=False)
def _guard_worlds(substep: int, local_bits: int,
                  history: wp.array2d(dtype=int), failed: wp.array(dtype=wp.bool),
                  qpos: wp.array2d(dtype=float), qvel: wp.array2d(dtype=float),
                  qacc: wp.array2d(dtype=float), rest: wp.array(dtype=float),
                  q: wp.array2d(dtype=float), qd: wp.array2d(dtype=float),
                  warmstart: wp.array2d(dtype=float)):
    # One lane per world. Read *every* solver step, including transient bits
    # that Newton clears on the next one. Keep failed worlds safe until reset.
    row = wp.tid()
    code = history[substep, row]
    bad = failed[row] or ((code & local_bits) != 0)
    for k in range(qpos.shape[1]):
        if not wp.isfinite(qpos[row, k]):
            bad = True
    for k in range(qvel.shape[1]):
        if not wp.isfinite(qacc[row, k]) or not (wp.abs(qvel[row, k]) <= 1000.0):
            bad = True
    if bad:
        failed[row] = True
        for k in range(q.shape[1]):
            q[row, k] = rest[k]
        for k in range(qd.shape[1]):
            qd[row, k] = 0.0
            warmstart[row, k] = 0.0


class Guard:
    """Wrap Newton's persistent buffers once. History and failures are per tick."""

    def __init__(self, qpos, qvel, qacc, rest, q, qd, warmstart):
        self.buffers = tuple(wp.from_torch(x) for x in (qpos, qvel, qacc, rest, q, qd, warmstart))

    def tick(self, history, failed):
        self.tick_buffers = (wp.from_torch(history), wp.from_torch(failed))

    def check(self, substep, local):
        wp.launch(_guard_worlds, dim=self.buffers[0].shape[0],
                  inputs=[substep, local, *self.tick_buffers, *self.buffers])


def controls(clock, params, steps, previous, command):
    """Prepare delayed PD targets and perturbations for all 2 ms substeps at once."""
    tick = clock[:, None]
    issued = torch.where((tick < params["delay"])[..., None], previous, command)
    t = steps * len(clock) - params["push_tick"] + tick
    active = (t >= 0) & (t % domain.PUSH_PERIOD < domain.PUSH_DURATION)
    sign = torch.where((t // domain.PUSH_PERIOD) % 2 == 0, 1., -1.)
    force = params["wrench"] * (sign * active)[..., None]
    force[..., 2].abs_()
    return issued, force


def toy_contacts(clock, history, cooldown):
    """Reduce per-substep peaks exactly, with the existing 10-substep refractory period.

    Once any hit sets the cooldown to the length of this tick, that tile
    cannot fire again in the tick. Its first hit can fire only if the old
    cooldown has elapsed. Its last hit determines the next cooldown.
    """
    hit = history > challenges.TOY_THRESHOLD
    times = clock[:, None, None]
    first = torch.where(hit, times, len(clock)).amin(0)
    events = ((first < len(clock)) & (first >= cooldown)).sum(-1, dtype=torch.int32)
    last = torch.where(hit, times + 1, 0).amax(0)
    remaining = torch.where(last > 0, last, (cooldown - len(clock)).clamp_min(0))
    return remaining, events, history.amax((0, 2))


def upload_fields(fields, device):
    """Transfer all per-reset float fields in one copy. Keep their original shapes."""
    flat = np.concatenate([v.ravel() for v in fields.values()], dtype=np.float32)
    values = torch.from_numpy(flat).to(device, non_blocking=True)
    pieces = values.split([x.size for x in fields.values()])
    return {key: v.view(fields[key].shape) for key, v in zip(fields, pieces)}
