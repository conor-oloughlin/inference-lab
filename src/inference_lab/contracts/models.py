"""Identity and prepared inputs shared by serving components."""

from dataclasses import dataclass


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
