"""Deterministic backend shared by tests that exercise the serving lifecycle."""

from collections.abc import Iterator
from threading import Event

from inference_lab.contracts import (
    Failure,
    GenerationError,
    GenerationEvent,
    GenerationFinished,
    ModelInfo,
    PreparedPrompt,
    TextDelta,
    Usage,
)


class FakeBackend:
    model_info = ModelInfo("local-model", None, "cpu", "test", 32)

    def __init__(self, *, fail_after_tokens: int | None = None) -> None:
        self.fail_after_tokens = fail_after_tokens
        self.closed = False

    def prepare(self, prompt: str) -> PreparedPrompt:
        # Real tokenizers may combine several characters into one token.
        # Using UTF-8 bytes makes this fixture predictable without a model download.
        return PreparedPrompt(tuple(prompt.encode("utf-8")))

    def generate(
        self, prompt: PreparedPrompt, max_tokens: int, cancelled: Event
    ) -> Iterator[GenerationEvent]:
        pieces = ("Hello", " world")
        completion_tokens = min(max_tokens, len(pieces))
        for index, text in enumerate(pieces[:completion_tokens]):
            self._check_before_step(cancelled, index)
            yield TextDelta(text, index + 1)

        self._check_before_step(cancelled, completion_tokens)
        reason = "stop" if completion_tokens == len(pieces) else "length"
        yield GenerationFinished(reason, Usage(prompt.prompt_tokens, completion_tokens))

    def close(self) -> None:
        self.closed = True

    def _check_before_step(self, cancelled: Event, generated_tokens: int) -> None:
        if cancelled.is_set():
            raise GenerationError(Failure.CANCELLED)
        if self.fail_after_tokens == generated_tokens:
            raise GenerationError(Failure.BACKEND)
