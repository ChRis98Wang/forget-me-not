"""Projection cache scoped to one no-grad rollout, rebuilt after each PPO update.

The live state remains the canonical 200 input tokens per layer. This cache
is temporary and never used by packed replay, deployment or checkpoints.
"""
import torch


class RolloutKV:
    @staticmethod
    def nbytes(bank, count, dtype=torch.float32):
        """Persistent cache size, excluding bounded projection/gather temporaries."""
        width = bank.memory_length + 1
        elements = bank.num_layers * bank.d_model * (2 * count * width + bank.code_count)
        return elements * dtype.itemsize + count * width * torch.int64.itemsize

    @torch.no_grad()
    def __init__(self, bank, state):
        self.bank = bank
        self.chunk = 256 if state.is_cuda else 128
        self._version = bank.layers[0].k_proj.weight._version
        n, m, d = len(state), bank.memory_length, bank.d_model
        # One scratch slot per robot for the current frame, after the retained
        # entries. Logical positions map to physical slots in the flattened table.
        self.slots = torch.arange(n * (m + 1), device=state.device).view(n, m + 1)
        self.table = state.new_empty(bank.num_layers, n * (m + 1), 2 * d)
        self.relative = []
        cache = bank._unpack(state[None])[0]
        for i, block in enumerate(bank.layers):
            self.relative.append(block.r_proj(bank.relative_table))
            target = self.table[i].view(n, m + 1, 2 * d)
            for start in range(0, n, self.chunk):
                part = slice(start, start + self.chunk)
                h = block.attention_norm(cache[part, i])
                target[part, :m, :d].copy_(block.k_proj(h))
                target[part, :m, d:].copy_(block.v_proj(h))
                del h

    def rows(self, bank, ids):
        if torch.is_grad_enabled():
            raise RuntimeError("Rollout K/V cannot be reused in differentiable replay")
        if bank is not self.bank or self._version != bank.layers[0].k_proj.weight._version:
            raise RuntimeError("Rebuild rollout K/V from the current memory bank after PPO")
        return _KVRows(self, ids)

    @torch.no_grad()
    def reset(self, ids):
        # The live state's validity bits are all false following a reset.
        # Discard old projections as well. Any permutation of empty slots is valid.
        self.table.index_fill_(1, self.slots.index_select(0, ids).flatten(), 0.)


class _KVRows:
    """The same fresh robots and physical slots for every Transformer layer."""

    def __init__(self, owner, ids):
        self.owner = owner
        self.ids = ids
        self.slots = owner.slots[ids]
        self.index = self.slots.flatten()
        self.scratch = self.slots[:, -1].contiguous()

    def project(self, layer, normalized):
        # Attention still sees exactly the original logical key order. Only
        # the new entry needs layer-specific projections for each camera tick.
        block = self.owner.bank.layers[layer]
        token = normalized[:, 0]
        kv = torch.cat((block.k_proj(token), block.v_proj(token)), -1)
        table = self.owner.table[layer]
        table.index_copy_(0, self.scratch, kv)
        entries = table.index_select(0, self.index).view(*self.slots.shape, -1)
        k, v = entries.chunk(2, -1)
        return k, v, self.owner.relative[layer]

    def advance(self, chosen, cache, frame):
        # Keep a permutation of all M+1 physical slots. If the departing FIFO
        # token is promoted, reuse the evicted long-term slot next. Otherwise
        # the departing token itself becomes scratch. Move IDs, not K/V vectors.
        long = self.owner.bank.long_term_length
        retained, departing = self.slots[:, :long], self.slots[:, long:long+1]
        evicted = torch.where(chosen, retained, -1).amax(-1, keepdim=True)
        scratch = torch.where(evicted >= 0, evicted, departing)
        following = torch.cat((torch.where(chosen, departing, retained),
                               self.slots[:, long+1:], scratch), 1)
        self.owner.slots[self.ids] = following

        # Only one long-term slot can change. Avoid two full concatenations
        # of all layer inputs per camera tick. If there is no promotion, the
        # outgoing slot is overwritten with itself before the FIFO shifts.
        column = torch.arange(long, device=cache.device)
        dest = torch.where(chosen, column, long).amin(-1)
        cache.scatter_(2, dest[:, None, None, None].expand(-1, cache.shape[1], 1, cache.shape[3]),
                       cache[:, :, long:long+1].clone())
        cache[:, :, long:-1].copy_(cache[:, :, long+1:].clone())
        cache[:, :, -1].copy_(frame)
