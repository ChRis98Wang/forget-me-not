"""Exact reverse GAE recurrence for the GPU Lab rollout, one lane per Warp thread."""
import torch
import warp as wp


wp.set_module_options({"enable_backward": False, "fast_math": False, "fuse_fp": False})


@wp.kernel(enable_backward=False)
def _advantages(reward: wp.array2d[float], value: wp.array2d[float],
                bootstrap: wp.array2d[float], done: wp.array2d[wp.bool],
                gamma: float, decay: float, out: wp.array2d[float]):
    i = wp.tid()
    carry = float(0.)
    for offset in range(reward.shape[0]):
        t = reward.shape[0] - 1 - offset
        delta = reward[t, i] + gamma * bootstrap[t, i] - value[t, i]
        factor = wp.where(done[t, i], 0., decay)
        carry = delta + factor * carry
        out[t, i] = carry


def lab_advantages(reward, value, bootstrap, done, gamma=.99, lam=.7):
    """Bootstrap is already corrected for time limits. Cut only on actual resets."""
    if reward.ndim != 2 or done.dtype != torch.bool or any(
            x.dtype != torch.float32 for x in (reward, value, bootstrap)):
        raise TypeError("Expected float32 [time, env] trajectories and boolean reset flags")
    if any(x.device != reward.device or x.shape != reward.shape for x in (value, bootstrap, done)):
        raise ValueError("All GAE inputs must share shape and device")
    out = torch.empty_like(reward)
    wp.init()
    stream = wp.stream_from_torch(torch.cuda.current_stream(reward.device)) if reward.is_cuda else None
    wp.launch(_advantages, dim=reward.shape[1], device=str(reward.device), stream=stream,
              inputs=[wp.from_torch(x) for x in (reward, value, bootstrap, done)] + [gamma, gamma * lam],
              outputs=[wp.from_torch(out)])
    return out
