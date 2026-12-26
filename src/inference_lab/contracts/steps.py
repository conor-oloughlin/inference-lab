"""Iteration-level execution contract. The worker exclusively owns all slots."""

from dataclasses import dataclass
from typing import Literal, Protocol

from .models import ModelInfo, PreparedPrompt


@dataclass(frozen=True, slots=True)
class Token:
    """One generated token, including a possible EOS or buffered text flush."""

    text: str
    finish: Literal["stop", "length"] | None = None


class StepBackend(Protocol):
    """Rows in each result correspond to the input slots in the same order."""

    model_info: ModelInfo
    capacity: int
    cache_bytes: int

    def prepare(self, prompt: str) -> PreparedPrompt: ...

    def start(self, slot: int, prompt: PreparedPrompt, max_tokens: int) -> None: ...

    def prefill(self, chunks: list[tuple[int, int]]) -> list[Token | None]:
        """Consume (slot, token count) chunks. Only a completed prompt emits a token."""
        ...

    def decode(self, slots: list[int]) -> list[Token]:
        """Advance each listed sequence by one token."""
        ...

    def release(self, slot: int) -> None:
        """Invalidate all sequence state, including any partially written cache."""
        ...

    def close(self) -> None: ...
