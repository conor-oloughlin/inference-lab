"""Synchronous inference backend interface."""

from collections.abc import Iterator
from threading import Event
from typing import Protocol

from .generation import GenerationEvent
from .models import ModelInfo, PreparedPrompt


class Backend(Protocol):
    @property
    def model_info(self) -> ModelInfo: ...

    def prepare(self, prompt: str) -> PreparedPrompt: ...

    def generate(
        self, prompt: PreparedPrompt, max_tokens: int, cancelled: Event
    ) -> Iterator[GenerationEvent]: ...

    def close(self) -> None: ...
