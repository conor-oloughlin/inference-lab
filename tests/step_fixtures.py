"""Deterministic, gated iteration backend with observable slot ownership."""

from threading import Event

from inference_lab.contracts import ModelInfo, PreparedPrompt
from inference_lab.contracts.steps import Token


class FakeSteps:
    model_info = ModelInfo("local-model", None, "cpu", "test", 64)
    cache_bytes = 512

    def __init__(self, capacity=2):
        self.capacity = capacity
        self.rows = {}
        self.events = []
        self.block = None
        self.entered = Event()
        self.resume = Event()
        self.fail = None
        self.closed = False

    def prepare(self, prompt):
        if prompt == "broken":
            raise RuntimeError("private tokenizer details")
        return PreparedPrompt(tuple(prompt.encode()))

    def start(self, slot, prompt, max_tokens):
        assert 0 <= slot < self.capacity and slot not in self.rows
        self.rows[slot] = [bytes(prompt.token_ids).decode(), prompt.prompt_tokens, max_tokens, 0]
        self.events.append(("start", slot, self.rows[slot][0]))

    def _before(self, kind, slots):
        self.events.append((kind, tuple(slots)))
        if kind == self.block:
            self.block = None
            self.entered.set()
            assert self.resume.wait(4)
        if kind == self.fail:
            self.fail = None
            raise RuntimeError("private forward error")

    def _next(self, slot):
        seq = self.rows[slot]
        assert seq[1] == 0
        seq[3] += 1
        end = "stop" if seq[0] == "eos" else "length" if seq[3] == seq[2] else None
        return Token(seq[0][0], end)

    def prefill(self, chunks):
        self._before("prefill", chunks)
        results = []
        for slot, count in chunks:
            self.rows[slot][1] -= count
            results.append(None if self.rows[slot][1] else self._next(slot))
        return results

    def decode(self, slots):
        self._before("decode", slots)
        return [self._next(slot) for slot in slots]

    def release(self, slot):
        self.rows.pop(slot, None)
        self.events.append(("release", slot))

    def close(self):
        self.rows.clear()
        self.closed = True
