"""Aggregate serving metrics interface."""

from typing import Literal, Protocol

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

    def configure_engine(
        self, mode: str, capacity: int, window_ms: float, chunk_tokens: int,
        cache_bytes: int, context_window: int,
    ) -> None: ...

    def set_active(self, active: int, cached: int) -> None: ...

    def record_step(self, rows: int, prefill_tokens: int) -> None: ...

    def record_token_time(self, first: bool, seconds: float) -> None: ...
