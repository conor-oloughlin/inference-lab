"""Dense, reusable cache for the full-attention Llama and Qwen2 adapters."""


class SlotCache:
    """Transformers calls update once per layer with this step's projected K/V.

    Each slot has an independent logical length. New tokens overwrite a slice of
    its storage. A 4-D causal mask hides unused tails, including previous owners'
    tokens. The scheduler serializes changes to the current batch and its slots.
    """

    def __init__(self, torch, config, capacity, context, device, dtype):
        heads = config.num_key_value_heads
        dim = getattr(config, "head_dim", None) or config.hidden_size // config.num_attention_heads
        self.context = context
        self.lengths = [0] * capacity
        self.storage = torch.zeros(
            (config.num_hidden_layers, 2, capacity, context, heads, dim),
            dtype=dtype, device=device,
        )
        self.allocated_bytes = self.storage.numel() * self.storage.element_size()
        self._torch = torch
        self._positions = torch.arange(context, device=device)

    def begin(self, slots: list[int], counts: list[int]):
        """Plan a left-padded forward pass and return logical positions and mask."""
        torch = self._torch
        self.slots = slots
        self.starts = [self.lengths[s] for s in slots]
        self.ends = [start + count for start, count in zip(self.starts, counts, strict=True)]
        self.width = max(counts)
        self.limit = max(self.ends)
        if self.limit > self.context or min(counts) < 1:
            raise ValueError("Invalid KV write range.")
        self.counts = counts
        self.rows = torch.tensor(slots, device=self.storage.device, dtype=torch.long)
        self.contiguous = slots == list(range(slots[0], slots[0] + len(slots)))
        # Only the final logits of each row are read. Padded queries use
        # position zero to avoid fully masked rows and are never cached.
        ends = torch.tensor(self.ends, device=self.storage.device, dtype=torch.long)
        positions = (ends[:, None] - self.width + self._positions[:self.width]).clamp_min_(0)
        self.write_indices = self.rows * self.context + ends - 1
        mask = self._positions[:self.limit] <= positions[:, None, :, None]
        return positions, mask

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        keys, values = self.storage[layer_idx].unbind(0)
        if self.width == 1:
            # One indexed write per tensor across all decoding sequences.
            keys.flatten(0, 1).index_copy_(0, self.write_indices, key_states[:, :, 0])
            values.flatten(0, 1).index_copy_(0, self.write_indices, value_states[:, :, 0])
        else:
            for row, slot in enumerate(self.slots):
                start, end, count = self.starts[row], self.ends[row], self.counts[row]
                keys[slot, start:end].copy_(key_states[row, :, -count:].transpose(0, 1))
                values[slot, start:end].copy_(value_states[row, :, -count:].transpose(0, 1))

        return self._select(keys), self._select(values)

    def _select(self, tensor):
        # The common packed case is a view. Gather only live columns for holes.
        prefix = tensor[:, :self.limit]
        if self.contiguous:
            prefix = prefix[self.slots[0]:self.slots[-1] + 1]
        else:
            prefix = prefix.index_select(0, self.rows)
        return prefix.transpose(1, 2)

    def commit(self):
        for slot, end in zip(self.slots, self.ends, strict=True):
            self.lengths[slot] = end

    def release(self, slot):
        self.lengths[slot] = 0
