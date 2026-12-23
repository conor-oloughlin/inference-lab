"""Request scheduling and cancellation interfaces."""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Protocol

from .generation import GenerationEvent


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    request_id: str
    prompt: str
    max_tokens: int
    deadline: float


class ScheduledGeneration(Protocol):
    def __aiter__(self) -> AsyncIterator[GenerationEvent]: ...

    def cancel(self) -> None: ...


class Scheduler(Protocol):
    def submit(self, request: GenerationRequest) -> ScheduledGeneration: ...
