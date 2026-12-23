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
        self.heads = bank.layers[0].num_heads
        # Interleave K and V by head within each physical slot. A single
        # gather can then produce both in (robot, head, time, feature) order.
        self.table = state.new_empty(bank.num_layers, n * (m + 1), 2 * d)
        self.relative = []
        cache = bank._unpack(state[None])[0]
        for i, block in enumerate(bank.layers):
            self.relative.append(block.r_proj(bank.relative_table))
            target = self.table[i].view(n, m + 1, self.heads, 2, d // self.heads)
            for start in range(0, n, self.chunk):
                part = slice(start, start + self.chunk)
                h = block.attention_norm(cache[part, i])
                target[part, :m, :, 0].copy_(block.k_proj(h).unflatten(-1, (self.heads, -1)))
                target[part, :m, :, 1].copy_(block.v_proj(h).unflatten(-1, (self.heads, -1)))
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
        heads = torch.arange(owner.heads, device=self.slots.device)
        self.index = (self.slots[:, None] * owner.heads + heads[None, :, None]).flatten()
        self.scratch = self.slots[:, -1].contiguous()

    def read(self, state):
        # T1 uses attention_score, pose tags and a held readout in both banks.
        # Select all per-frame metadata at once. Keep a view of the full token
        # store and defer selecting rows until the exact layers/slots are known.
        bank = self.owner.bank
        m, d = bank.memory_length, bank.d_model
        split = bank.cache_state_dim - m
        cache = state[:, :split].view(len(state), bank.num_layers, m, d)
        self.metadata = state[:, split:bank.backbone_state_dim + bank.selection_state_dim]
        flags, held, _, n, tau, scores, tags = self.metadata[self.ids].split(
            (m, bank.memory_dim, bank.extra_state_dim - bank.memory_dim, 1, m, m, 3*m), -1)
        # Only fresh camera rows enter this path, even just after a reset.
        counter = n.new_full((len(n),), bank.frame_stride)
        return cache, flags, held, counter, n[:, 0], tau, scores, tags.view(-1, 3, m)

    def write(self, parts):
        self.metadata[self.ids] = torch.cat(parts, dim=-1)

    def project(self, layer, normalized):
        # Attention still sees exactly the original logical key order. Only
        # the new entry needs layer-specific projections for each camera tick.
        block = self.owner.bank.layers[layer]
        token = normalized[:, 0]
        heads = self.owner.heads
        kv = torch.stack((block.k_proj(token).view(len(token), heads, -1),
                          block.v_proj(token).view(len(token), heads, -1)), 2)
        table = self.owner.table[layer]
        table.index_copy_(0, self.scratch, kv.flatten(1))
        # The public attention shape remains [B, T, H, D]. Its B,H axes
        # now flatten as a view for both contractions, avoiding two copies.
        by_head = table.view(-1, 2 * block.head_dim)
        entries = by_head.index_select(0, self.index).view(len(token), heads, self.slots.shape[1], -1)
        k, v = entries.transpose(1, 2).chunk(2, -1)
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
        if isinstance(self.ids, slice):
            cache = cache[self.ids]
            cache.scatter_(2, dest[:, None, None, None].expand(-1, cache.shape[1], 1, cache.shape[3]),
                           cache[:, :, long:long+1].clone())
            cache[:, :, long:-1].copy_(cache[:, :, long+1:].clone())
            cache[:, :, -1].copy_(frame)
        else:
            # Advanced indexing makes a private copy of only the 40 FIFO
            # entries. Move the departing token before shifting that FIFO.
            recent = cache[self.ids, :, long:]
            cache[self.ids, :, dest] = recent[:, :, 0]
            cache[self.ids, :, long:-1] = recent[:, :, 1:]
            cache[self.ids, :, -1] = frame
