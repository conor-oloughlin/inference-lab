"""Validated limits for scheduler admission and iteration planning."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal


@dataclass(frozen=True, slots=True)
class SchedulerLimits:
    queue_capacity: int = 8
    max_prompt_tokens: int = 2048
    max_output_tokens: int = 256

    def __post_init__(self) -> None:
        if type(self.queue_capacity) is not int or self.queue_capacity < 0:
            raise ValueError("Queue capacity must be a non-negative integer.")
        if type(self.max_prompt_tokens) is not int or self.max_prompt_tokens < 1:
            raise ValueError("Max prompt tokens must be a positive integer.")
        if type(self.max_output_tokens) is not int or self.max_output_tokens < 1:
            raise ValueError("Max output tokens must be a positive integer.")


@dataclass(frozen=True, slots=True)
class BatchPolicy:
    mode: Literal["serial", "fixed", "continuous"] = "serial"
    max_batch_size: int = 4
    batch_window_ms: float = 2
    prefill_chunk_tokens: int = 128

    def __post_init__(self) -> None:
        if self.mode not in ("serial", "fixed", "continuous"):
            raise ValueError("Unknown scheduler mode.")
        if type(self.max_batch_size) is not int or self.max_batch_size < 1:
            raise ValueError("--max-batch-size must be positive.")
        if not isfinite(self.batch_window_ms) or self.batch_window_ms < 0:
            raise ValueError("--batch-window-ms must be finite and non-negative.")
        if type(self.prefill_chunk_tokens) is not int or self.prefill_chunk_tokens < 1:
            raise ValueError("--prefill-chunk-tokens must be positive.")

    @property
    def capacity(self) -> int:
        return 1 if self.mode == "serial" else self.max_batch_size
