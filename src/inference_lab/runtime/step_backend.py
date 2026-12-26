"""Batched, greedy full-attention execution on the model's device."""

from dataclasses import dataclass
from typing import Any

from inference_lab.contracts import Failure, GenerationError, ModelInfo, PreparedPrompt
from inference_lab.contracts.steps import Token

from .errors import BatchModelError
from .slot_cache import SlotCache


@dataclass(slots=True)
class _Sequence:
    prompt: PreparedPrompt
    budget: int
    streamer: Any
    previous: int | None = None
    generated: int = 0


class TorchStepBackend:
    """Maintain one cache and independent streaming decoders across forwards."""

    def __init__(self, torch, transformers, model, tokenizer, info: ModelInfo, capacity: int):
        config = model.config
        if (getattr(config, "model_type", None) not in {"llama", "qwen2"}
                or getattr(model.model, "has_sliding_layers", False)
                or config._attn_implementation != "sdpa"):
            raise BatchModelError("Batching requires a full-attention Llama or Qwen2 model with SDPA.")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Batch capacity must be positive.")
        self.capacity = capacity
        self.model_info = info
        self._torch = torch
        self._model = model
        self._tokenizer = tokenizer
        self._sequences: dict[int, _Sequence] = {}
        eos = model.generation_config.eos_token_id
        self._eos = {eos} if isinstance(eos, int) else set(eos or ())
        self._pad = model.generation_config.pad_token_id or 0
        self._cache = SlotCache(
            torch, config, capacity, info.context_window, info.device, next(model.parameters()).dtype,
        )
        self.cache_bytes = self._cache.allocated_bytes

        class RowStreamer(transformers.TextStreamer):
            def on_finalized_text(self, text, stream_end=False):
                self.piece += text

        self._streamer = RowStreamer

    def prepare(self, prompt: str) -> PreparedPrompt:
        if self._tokenizer is None:
            raise GenerationError(Failure.NOT_READY)
        return PreparedPrompt(tuple(self._tokenizer.encode(
            prompt, add_special_tokens=True, truncation=False, padding=False,
        )))

    def start(self, slot: int, prompt: PreparedPrompt, max_tokens: int) -> None:
        if self._model is None:
            raise GenerationError(Failure.NOT_READY)
        if not 0 <= slot < self.capacity or slot in self._sequences:
            raise ValueError("Invalid or occupied slot.")
        if not prompt.token_ids or max_tokens < 1 or prompt.prompt_tokens + max_tokens > self.model_info.context_window:
            raise GenerationError(Failure.TOKEN_LIMIT)
        decoder = self._streamer(self._tokenizer, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self._sequences[slot] = _Sequence(prompt, max_tokens, decoder)

    def prefill(self, chunks: list[tuple[int, int]]) -> list[Token | None]:
        rows = []
        for slot, count in chunks:
            seq = self._sequences[slot]
            start = self._cache.lengths[slot]
            if seq.previous is not None or not 0 < count <= seq.prompt.prompt_tokens - start:
                raise ValueError("Invalid prefill chunk.")
            rows.append(seq.prompt.token_ids[start:start + count])
        return self._forward([s for s, _ in chunks], rows)

    def decode(self, slots: list[int]) -> list[Token]:
        rows = []
        for slot in slots:
            token = self._sequences[slot].previous
            if token is None:
                raise ValueError("Prompt is incomplete.")
            rows.append((token,))
        results = self._forward(slots, rows)
        if any(result is None for result in results):
            raise RuntimeError("Missing decode result.")
        return [result for result in results if result is not None]

    def _forward(self, slots: list[int], rows: list[tuple[int, ...]]) -> list[Token | None]:
        torch = self._torch
        if not slots or len(set(slots)) != len(slots):
            raise ValueError("Each step requires distinct slots.")
        with torch.inference_mode():
            counts = list(map(len, rows))
            width = max(counts)
            ids = torch.tensor(
                [(self._pad,) * (width - len(row)) + row for row in rows],
                device=self.model_info.device, dtype=torch.long,
            )
            positions, mask = self._cache.begin(slots, counts)
            # The adapter owns per-row write offsets. Supplying explicit 2-D
            # RoPE positions and a 4-D mask bypasses the shared cache cursor.
            outputs = self._model(
                input_ids=ids, past_key_values=self._cache, use_cache=True,
                position_ids=positions, cache_position=positions[0],
                attention_mask=mask, logits_to_keep=1, return_dict=True,
            )
            self._cache.commit()
            # A single device-to-host transfer per batch. Keep row decoders on CPU.
            chosen = outputs.logits[:, -1].argmax(dim=-1).cpu()
            results = []
            for i, slot in enumerate(slots):
                seq = self._sequences[slot]
                if self._cache.lengths[slot] < seq.prompt.prompt_tokens:
                    results.append(None)
                    continue
                seq.previous = int(chosen[i])
                seq.generated += 1
                seq.streamer.piece = ""
                seq.streamer.put(chosen[i:i + 1])
                reason = None
                if seq.previous in self._eos:
                    reason = "stop"
                elif seq.generated == seq.budget:
                    reason = "length"
                if reason is not None:
                    seq.streamer.end()
                results.append(Token(seq.streamer.piece, reason))
            return results

    def release(self, slot: int) -> None:
        self._sequences.pop(slot, None)
        self._cache.release(slot)

    def close(self) -> None:
        self._sequences.clear()
        self._cache = self._model = self._tokenizer = None
