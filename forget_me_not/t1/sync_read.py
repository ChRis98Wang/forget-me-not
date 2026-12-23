"""Exposure-aligned FMN keys and a read-only query at the joint control rate.

The only extra sensor value is the age of the most recent ToF exposure.
Use the actor's detached proprioceptive odometer for all transformations.
"""
import torch
from torch import nn

from .gait import DT

# A fresh frame is accepted up to 150 ms old. Older held images never insert
# a key. Seven previous increments plus this tick cover 160 ms at 50 Hz.
HISTORY = 7
RECENT = 8


def exposure_offset(steps, age_s):
    """Exposure pose relative to the current pose, newest increment last.

    A fraction of a control period interpolates between the bracketing poses.
    Each increment is expressed in the heading *before* that step.
    """
    dx, dy, angle = steps.flip(-2).unbind(-1)
    reverse = -angle.cumsum(-1)
    c, s = reverse.cos(), reverse.sin()
    inverse = torch.stack((-c * dx + s * dy, -s * dx - c * dy, -angle), -1)
    index = torch.arange(steps.shape[-2], device=steps.device)
    weight = (age_s[..., None] / DT - index).clamp(0., 1.)
    return (inverse * weight[..., None]).sum(-2)


def exposure_poses(history, increments, age_s, episode, motion):
    """Batched replay. Express optical poses in each rollout segment's frame."""
    # Zero history for lanes reset after collection began, even for a frame
    # whose timestamp predates reset. History is oldest first.
    chain = torch.cat((history.transpose(0, 1), increments))
    windows = chain.unfold(0, HISTORY + 1, 1).transpose(-1, -2)
    ids = torch.cat((episode.new_zeros(HISTORY, episode.shape[1]), episode))
    same = ids.unfold(0, HISTORY + 1, 1) == episode[..., None]
    delta = exposure_offset(windows.masked_fill(~same[..., None], 0.), age_s)
    x, y, yaw = delta.unbind(-1)
    c, s = motion[..., 2].cos(), motion[..., 2].sin()
    return motion + torch.stack((c*x - s*y, s*x + c*y, yaw), -1)


def relative_pose(keys, origin):
    """Key poses in the query's heading frame. Yaw is used via sin/cos."""
    x, y, angle = (keys - origin[..., None, :]).unbind(-1)
    c, s = origin[..., 2:3].cos(), origin[..., 2:3].sin()
    return torch.stack((c*x + s*y, c*y - s*x, angle), -1)


class SyncReader(nn.Module):
    """Small residual attention over existing last-layer inputs. No cache writes."""

    def __init__(self, actor):
        super().__init__()
        if actor.recent_length < RECENT:
            raise ValueError("The sync reader needs eight recent FMN entries")
        width = 32
        self.query = nn.Linear(44 + 5 + 1, width)
        self.content = nn.Sequential(nn.LayerNorm(actor.d_model), nn.Linear(actor.d_model, 2 * width))
        self.position = nn.Linear(5, 2 * width, bias=False)
        self.out = nn.Linear(width, actor.memory_dim, bias=False)
        nn.init.normal_(self.out.weight, std=.01)

    def forward(self, held, sensors, age_s, tokens, pose, valid):
        """Query with current scaled proprioception, clock, waypoint and frame age."""
        query = self.query(torch.cat((sensors, age_s[..., None] * 10.), -1))
        x, y, yaw = pose.unbind(-1)
        # Even a single valid token has weight one. Include age in its
        # value so latency remains observable on the first few ticks.
        age = age_s[..., None].expand_as(x) * 10.
        geometry = torch.stack((x * 5., y * 5., yaw.sin(), yaw.cos() - 1., age), -1)
        key, value = (self.content(tokens) + self.position(geometry)).chunk(2, -1)
        scores = (query.unsqueeze(-2) * key).sum(-1) * key.shape[-1]**-.5
        # An empty bank contributes exactly zero, including before the first exposure.
        weights = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(-1) * valid
        return held + self.out((weights[..., None] * value).sum(-2))

    def online(self, actor, state, held, sensors, age_s):
        # Flat state starts with [layer, slot, channel] followed by flags.
        # View only the last layer's recent slots. _unpack would also run
        # round/clamp on the camera counter, unused in a read-only query.
        end = actor.cache_state_dim - actor.memory_length
        recent = state[:, end - RECENT * actor.d_model:end].view(-1, RECENT, actor.d_model)
        flags = state[:, actor.cache_state_dim - RECENT:actor.cache_state_dim]
        pose = actor._split_pose(state)[:, :, -RECENT:].transpose(1, 2)
        return self(held, sensors, age_s, recent, pose, flags > .5)

    def replay(self, held, sensors, age_s, cache, flags, tags, new_tokens, optical,
               valid, frame_ep, index, episode, motion):
        """Gather each tick's eight newest keys, including a frame arriving now."""
        keys = torch.cat((cache[:, -1, -RECENT:], new_tokens), 1)
        poses = torch.cat((tags[:, -RECENT:], optical), 1)
        ok = torch.cat((flags[:, -RECENT:] > .5, valid), 1)
        episodes = torch.cat((frame_ep.new_zeros(len(keys), RECENT), frame_ep), 1)
        # index counts arrivals through this tick. Ignore future, padded and
        # prior-episode keys even when lanes have different arrival schedules.
        slots = index[..., None] + torch.arange(RECENT, device=index.device)
        lane = torch.arange(len(keys), device=index.device)[:, None]
        mask = ok[lane, slots] & (episodes[lane, slots] == episode[..., None])
        relative = relative_pose(poses[lane, slots], motion)
        return self(held, sensors, age_s, keys[lane, slots], relative, mask)
