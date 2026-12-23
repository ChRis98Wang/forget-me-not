"""Keep only delivered ToF frames until a student rollout is replayed."""
import numpy as np
import torch


class DepthFrames:
    """Collect asynchronous arrivals without keeping references to held images.

    The camera already knows the same unique lane IDs on host and device.
    Compute destinations on the host while collecting, then upload them once.
    A reset can trigger an extra exposure so no fixed frame count is assumed.
    """

    def __init__(self):
        self._counts = None
        self._pixels = []
        self._slots = []

    @torch.no_grad()
    def append(self, image, fresh_device_ids, fresh_ids):
        if self._counts is None:
            self._counts = np.zeros(len(image), dtype=np.int64)
            self._shape = image.shape
            self._empty = image.new_empty(0)
        if image.shape != self._shape or len(fresh_device_ids) != len(fresh_ids):
            raise ValueError("Inconsistent ToF batch or arrival count")
        if not len(fresh_ids):
            return
        lanes = np.asarray(fresh_ids, dtype=np.int64)
        self._slots.append(self._counts[lanes] * len(image) + lanes)
        self._counts[lanes] += 1
        # This copy also isolates replay from later camera writes.
        self._pixels.append(image.index_select(0, fresh_device_ids))

    @torch.no_grad()
    def pack(self):
        """Consume the rollout and return [max arrivals, lanes, H, W].

        packed_replay masks padded frames using the original per-tick fresh
        flags, including when a lane only uses its pre-rollout visual state.
        """
        if self._counts is None:
            raise ValueError("Append a tick before packing ToF frames")
        frames = max(1, int(self._counts.max()))
        self._counts = None
        if not self._pixels:
            return self._empty.new_zeros((frames, *self._shape))
        pixels = torch.cat(self._pixels)
        self._pixels.clear()
        slots = torch.from_numpy(np.concatenate(self._slots)).to(pixels.device, non_blocking=True)
        self._slots.clear()
        result = pixels.new_zeros((frames, *self._shape))
        result.flatten(0, 1).index_copy_(0, slots, pixels)
        return result
