"""Transport-independent interfaces for the MVP serving pipeline."""

from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass
from enum import StrEnum
from threading import Event
from typing import Literal, Protocol


@dataclass(frozen=True, slots=True)
class ModelInfo:
    alias: str
    revision: str | None
    device: str
    precision: str
    context_window: int


@dataclass(frozen=True, slots=True)
class PreparedPrompt:
    token_ids: tuple[int, ...]

    @property
    def prompt_tokens(self) -> int:
        return len(self.token_ids)


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


@dataclass(frozen=True, slots=True)
class TextDelta:
    text: str
    completion_tokens: int


@dataclass(frozen=True, slots=True)
class GenerationFinished:
    reason: Literal["stop", "length"]
    usage: Usage


GenerationEvent = TextDelta | GenerationFinished


class Failure(StrEnum):
    NOT_READY = "model_not_ready"
    OVERLOADED = "queue_full"
    TOKEN_LIMIT = "token_limit_exceeded"
    TIMEOUT = "request_timeout"
    CANCELLED = "cancelled"
    BACKEND = "inference_failed"


class GenerationError(RuntimeError):
    """Carry a machine-readable failure without request content."""

    def __init__(self, failure: Failure) -> None:
        self.failure = failure
        super().__init__(failure.value)


class Backend(Protocol):
    @property
    def model_info(self) -> ModelInfo: ...

    def prepare(self, prompt: str) -> PreparedPrompt: ...

    def generate(
        self, prompt: PreparedPrompt, max_tokens: int, cancelled: Event
    ) -> Iterator[GenerationEvent]: ...

    def close(self) -> None: ...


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


RequestOutcome = Literal[
    "success", "invalid", "model_not_found", "not_ready",
    "overloaded", "timeout", "cancelled", "backend_error",
]


class MetricsRecorder(Protocol):
    def record_request(
        self, outcome: RequestOutcome, duration_seconds: float
    ) -> None: ...

    def set_queue_depth(self, depth: int) -> None: ...

    def record_queue_wait(self, duration_seconds: float) -> None: ...

    def record_generated_tokens(self, count: int) -> None: ...
