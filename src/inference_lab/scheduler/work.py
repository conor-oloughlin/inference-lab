"""One admitted request and its worker-owned generation state."""

from dataclasses import dataclass

from inference_lab.contracts import GenerationRequest, MetricsRecorder

from .handle import GenerationHandle


@dataclass(slots=True)
class Work:
    request: GenerationRequest
    handle: GenerationHandle
    admitted_at: float
    slot: int = -1
    prompt_tokens: int = 0
    consumed: int = 0
    prefill_round: int = 0
    generated: int = 0
    last_token_at: float | None = None

    @property
    def cached_tokens(self) -> int:
        # The latest prediction enters the KV cache on the next forward.
        return self.consumed + max(0, self.generated - 1)

    def observe(self, count: int, now: float, metrics: MetricsRecorder | None) -> None:
        if count <= self.generated:
            return
        if metrics is not None:
            metrics.record_generated_tokens(count - self.generated)
            if self.last_token_at is None:
                metrics.record_token_time(True, now - self.admitted_at)
            elif count == self.generated + 1:
                metrics.record_token_time(False, now - self.last_token_at)
        self.last_token_at = now
        self.generated = count
