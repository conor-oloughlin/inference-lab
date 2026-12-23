"""Generation events, usage, and failures."""

from dataclasses import dataclass
from enum import StrEnum
from typing import Literal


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
