"""Plan a decode round followed by one bounded prompt-processing pass."""

from collections.abc import Callable
from time import monotonic

from inference_lab.contracts import (
    Failure, GenerationError, GenerationFinished, MetricsRecorder, TextDelta, Usage,
)
from inference_lab.contracts.steps import StepBackend, Token

from .policy import BatchPolicy, SchedulerLimits
from .work import Work


class BatchRunner:
    """Run outside the admission lock. Only the worker can mutate slot state."""

    def __init__(
        self, backend: StepBackend, limits: SchedulerLimits, policy: BatchPolicy,
        metrics: MetricsRecorder | None, retire: Callable[[Work, GenerationFinished | Failure], None],
        report_active: Callable[[], None],
    ) -> None:
        self.backend = backend
        self.limits = limits
        self.policy = policy
        self.metrics = metrics
        self.retire = retire
        self.report_active = report_active
        self._round = 0

    def _finish(self, work: Work, outcome: GenerationFinished | Failure) -> None:
        # A failed release is fatal. Never give another request a possibly dirty slot.
        self.backend.release(work.slot)
        self.retire(work, outcome)

    def _interrupted(self, work: Work) -> bool:
        if work.handle.cancelled.is_set() or work.request.deadline <= monotonic():
            self._finish(work, Failure.CANCELLED if work.handle.cancelled.is_set() else Failure.TIMEOUT)
            return True
        return False

    def _prepare(self, work: Work) -> bool:
        if self.metrics is not None:
            self.metrics.record_queue_wait(monotonic() - work.admitted_at)
        try:
            prompt = self.backend.prepare(work.request.prompt)
            if (not 1 <= prompt.prompt_tokens <= self.limits.max_prompt_tokens
                    or prompt.prompt_tokens + work.request.max_tokens > self.backend.model_info.context_window):
                raise GenerationError(Failure.TOKEN_LIMIT)
            self.backend.start(work.slot, prompt, work.request.max_tokens)
            work.prompt_tokens = prompt.prompt_tokens
            return True
        except GenerationError as error:
            self._finish(work, error.failure)
        except Exception:
            self._finish(work, Failure.BACKEND)
        return False

    def iteration(self, ready: list[Work]) -> None:
        decode, pending = [], []
        for work in ready:
            if self._interrupted(work):
                continue
            (decode if work.generated else pending).append(work)
        if decode:
            # Reused slots can arrive out of order. Sorting lets the cache
            # return views when those rows occupy a contiguous range.
            self._step(sorted(decode, key=lambda w: w.slot), None)
        if not pending:
            return

        # Share the padded token budget between prompts. If the budget is
        # smaller than the active set, rotate the least recently served first.
        self._round += 1
        if self.policy.mode == "continuous":
            pending.sort(key=lambda w: w.prefill_round)
            pending = pending[:self.policy.prefill_chunk_tokens]
        prefill = []
        for work in pending:
            if self._interrupted(work):
                continue
            if not work.prompt_tokens and not self._prepare(work):
                continue
            prefill.append(work)

        # Tokenization of another row can race with this row's deadline.
        prefill = [work for work in prefill if not self._interrupted(work)]
        if prefill:
            counts = [work.prompt_tokens - work.consumed for work in prefill]
            if self.policy.mode == "continuous":
                width = self.policy.prefill_chunk_tokens // len(prefill)
                counts = [min(width, n) for n in counts]
            for work in prefill:
                work.prefill_round = self._round
            if decode:
                self.report_active()
            self._step(prefill, counts)

    def _step(self, rows: list[Work], chunks: list[int] | None) -> None:
        slots = [work.slot for work in rows]
        try:
            if chunks is None:
                results = self.backend.decode(slots)
            else:
                results = self.backend.prefill(list(zip(slots, chunks, strict=True)))
            if len(results) != len(rows):
                raise RuntimeError("Backend returned a different batch size.")
        except Exception as error:
            # A failed forward may have modified every participating cache row.
            failure = error.failure if isinstance(error, GenerationError) else Failure.BACKEND
            for work in rows:
                self._finish(work, failure)
            return

        now = monotonic()
        if self.metrics is not None:
            self.metrics.record_step(len(rows), sum(chunks) if chunks else 0)
        for i, (work, token) in enumerate(zip(rows, results, strict=True)):
            if chunks is not None:
                work.consumed += chunks[i]
            if token is not None:
                work.observe(work.generated + 1, now, self.metrics)
            if self._interrupted(work):
                continue
            if (token is None) != (work.consumed < work.prompt_tokens):
                self._finish(work, Failure.BACKEND)
            elif token is not None:
                self._publish(work, token)

    def _publish(self, work: Work, token: Token) -> None:
        count = work.generated
        if (token.finish == "length" and count != work.request.max_tokens
                or token.finish is None and count >= work.request.max_tokens):
            self._finish(work, Failure.BACKEND)
            return
        if not work.handle.publish(TextDelta(token.text, count)):
            self._finish(work, Failure.CANCELLED)
        elif token.finish is not None:
            self._finish(work, GenerationFinished(token.finish, Usage(work.prompt_tokens, count)))
