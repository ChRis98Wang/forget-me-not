"""Synchronous CPU MuJoCo groups. Workers own physics, the parent owns the policy.

Each group writes a disjoint slice of a shared depth buffer before replying.
Only fresh 10 Hz frames update it. Returned batches own their storage so a
subsequent step or partial reset cannot change an earlier rollout observation.
"""
import multiprocessing as mp
import signal
import time
import traceback

import numpy as np

from .depth import HEIGHT, WIDTH
from .env import T1Env


def _snapshot(cfg):
    # A curriculum may update the caller's dict in place. Retain the values
    # actually used by each live environment, including its mount coordinates.
    cfg = dict(cfg)
    if isinstance(cfg.get("mount"), (list, np.ndarray)):
        cfg["mount"] = tuple(cfg["mount"])
    return cfg


class _Group:
    def __init__(self, count, cfg, seed, depth):
        self.seed = seed
        self.envs = [T1Env(seed=seed + i, **cfg) for i in range(count)]
        self.configs = [_snapshot(cfg)] * count
        self.depth = depth

    def _store(self, i, obs):
        frame = obs.pop("depth")
        if obs["fresh"]:
            self.depth[i] = frame

    def run(self, actions, mask, cfg):
        if actions is not None:
            results = [env.step(a) for env, a in zip(self.envs, actions)]
            for i, row in enumerate(results):
                self._store(i, row[0])
            return results

        rows = []
        if cfg is not None:
            cfg = _snapshot(cfg)
        for i in np.flatnonzero(mask):
            env = self.envs[i]
            if cfg is not None and cfg != self.configs[i]:
                # Changing curriculum must neither reset other episodes nor
                # replay the first random layout when returning to a level.
                old = env
                env = self.envs[i] = T1Env(seed=self.seed + i, **cfg)
                env.rng = old.rng
                if old.speed_rng is not None and env.speed_rng is not None:
                    env.speed_rng = old.speed_rng
                if old.wp_rng is not None and env.wp_rng is not None:
                    env.wp_rng = old.wp_rng
                # Dynamics and depth each have a separate per-lane random stream.
                if cfg.get("dr_preset", "off") == self.configs[i].get("dr_preset", "off"):
                    env.dr = old.dr
                if cfg.get("vision_dr", "off") == self.configs[i].get("vision_dr", "off"):
                    env.visual = old.visual
                    env.vision_steps = old.vision_steps
                self.configs[i] = cfg
            obs = env.reset()
            self._store(i, obs)
            rows.append(obs)
        return rows


def _worker(pipe, section, cfg, seed, shared):
    # The parent drains this update and then closes its pipes on a group stop.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    try:
        depth = np.frombuffer(shared, np.float32).reshape(-1, HEIGHT, WIDTH)[section]
        group = _Group(len(depth), cfg, seed + section.start, depth)
        pipe.send(None)  # Startup handshake, including configuration validation.
        while True:
            request = pipe.recv()
            pipe.send(group.run(*request))
    except (EOFError, ConnectionError):
        pass  # Parent closed its pipe.
    except BaseException:
        pipe.send(traceback.format_exc())
    finally:
        pipe.close()


def _receive(pipe):
    if not pipe.poll(120):
        raise TimeoutError("T1 physics worker did not respond within 120 s")
    try:
        reply = pipe.recv()
    except EOFError as exc:
        raise RuntimeError("T1 physics worker exited unexpectedly") from exc
    if isinstance(reply, str):
        raise RuntimeError("T1 physics worker failed:\n" + reply)
    return reply


def _batch(rows, depth):
    fields = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    return dict(fields, depth=depth)


class VectorEnv:
    """Fixed-order batches with explicit reset after terminal bootstrapping.

    Each slot starts with seed + index, independent of worker count. Use as
    a context manager. Pass workers=0 for in-process execution and debugging.
    """

    def __init__(self, count, env_cfg, seed, workers=0):
        if count < 1 or workers < 0:
            raise ValueError("Expected count >= 1 and workers >= 0")
        self._closed = False
        self._workers = []
        self._local = None
        workers = min(workers, count)
        if not workers:
            self._depth = np.empty((count, HEIGHT, WIDTH), np.float32)
            self._local = _Group(count, env_cfg, seed, self._depth)
            return

        ctx = mp.get_context("spawn")  # Never fork a CUDA context.
        shared = ctx.RawArray("f", count * HEIGHT * WIDTH)
        self._depth = np.frombuffer(shared, np.float32).reshape(count, HEIGHT, WIDTH)
        try:
            for i in range(workers):
                section = slice(i * count // workers, (i + 1) * count // workers)
                parent, child = ctx.Pipe()
                process = ctx.Process(target=_worker, daemon=True,
                                      args=(child, section, env_cfg, seed, shared))
                process.start()
                child.close()
                self._workers.append((section, parent, process))
            for _, pipe, _ in self._workers:
                _receive(pipe)
        except BaseException:
            self.close()
            raise

    def __len__(self):
        return len(self._depth)

    def __getitem__(self, index):
        if self._local is None:
            raise RuntimeError("Direct environment access requires workers=0")
        return self._local.envs[index]

    def _dispatch(self, actions=None, mask=None, cfg=None):
        if self._closed:
            raise RuntimeError("VectorEnv is closed")
        try:
            if self._local is not None:
                return self._local.run(actions, mask, cfg)
            pending = []
            for section, pipe, _ in self._workers:
                if actions is not None:
                    pipe.send((actions[section], None, None))
                elif mask[section].any():
                    pipe.send((None, mask[section], cfg))
                else:
                    continue
                pending.append(pipe)
            return [row for pipe in pending for row in _receive(pipe)]
        except BaseException:
            # No worker may continue after a partially completed batch.
            self.close()
            raise

    def reset(self):
        return self.reset_done(np.ones(len(self), dtype=bool))

    def reset_done(self, done, env_cfg=None):
        """Reset selected rows in index order, optionally with a new full config."""
        mask = np.asarray(done, dtype=bool)
        if mask.shape != (len(self),):
            raise ValueError("Expected one reset flag per environment")
        if not mask.any():
            return None
        rows = self._dispatch(mask=mask, cfg=env_cfg)
        return _batch(rows, self._depth[mask])

    def step(self, actions):
        """Return final observations without auto-reset, including timeouts."""
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (len(self), 12) or not np.isfinite(actions).all():
            raise ValueError("Expected 12 finite actions per environment")
        rows, rewards, terms, timeouts, infos = zip(*self._dispatch(actions=actions))
        return (_batch(rows, self._depth.copy()), np.asarray(rewards, dtype=np.float32),
                np.asarray(terms, dtype=bool), np.asarray(timeouts, dtype=bool), list(infos))

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._local = None
        for _, pipe, _ in self._workers:
            pipe.close()
        deadline = time.monotonic() + 2
        for _, _, process in self._workers:
            process.join(timeout=max(0, deadline - time.monotonic()))
            if process.is_alive():
                process.kill()
                process.join()
            process.close()
        self._workers.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
