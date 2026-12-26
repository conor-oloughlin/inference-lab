"""Share bounded admission and cancellation across serial and batched workers."""

import logging
from functools import partial
from threading import Condition, Thread
from time import monotonic
from typing import cast

from inference_lab.contracts import (
    Backend, Failure, GenerationError, GenerationFinished, GenerationRequest, MetricsRecorder,
    ScheduledGeneration,
)
from inference_lab.contracts.steps import StepBackend

from .batch import BatchRunner
from .handle import GenerationHandle
from .policy import BatchPolicy, SchedulerLimits
from .work import Work

LOGGER = logging.getLogger(__name__)


class InferenceScheduler:
    """Own one model and reserve capacity until worker-side cleanup completes."""

    def __init__(
        self, backend: Backend | StepBackend, limits: SchedulerLimits, *,
        metrics: MetricsRecorder | None = None, policy: BatchPolicy = BatchPolicy(),
    ) -> None:
        self._backend = backend
        self._limits = limits
        self._policy = policy
        self._metrics = metrics
        self._condition = Condition()
        self._accepting = True
        self._sealed = False
        self._active: dict[GenerationHandle, Work] = {}
        self._waiting: dict[GenerationHandle, Work] = {}
        self._batch: BatchRunner | None = None
        self._worker = Thread(target=self._serve, name="inference-lab-worker")
        try:
            self.model_info = backend.model_info
            cache_bytes = 0
            if policy.mode != "serial":
                steps = cast(StepBackend, backend)
                if steps.capacity != policy.capacity:
                    raise ValueError("Scheduler and cache capacities must match.")
                self._batch = BatchRunner(steps, limits, policy, metrics, self._retire, self._report_active)
                cache_bytes = steps.cache_bytes
            if metrics is not None:
                metrics.configure_engine(
                    policy.mode, policy.capacity, policy.batch_window_ms if policy.mode == "fixed" else 0,
                    policy.prefill_chunk_tokens if policy.mode == "continuous" else 0,
                    cache_bytes, self.model_info.context_window,
                )
            self._worker.start()
        except Exception:
            self._close_backend()
            raise

    @property
    def available(self) -> bool:
        with self._condition:
            return self._accepting

    def _space(self) -> bool:
        return not self._sealed and len(self._active) < self._policy.capacity

    def _reserve(self, work: Work) -> None:
        used = {w.slot for w in self._active.values()}
        work.slot = next(i for i in range(self._policy.capacity) if i not in used)
        self._active[work.handle] = work
        self._condition.notify()

    def submit(self, request: GenerationRequest) -> ScheduledGeneration:
        """Reject impossible output budgets before they can displace valid work."""
        with self._condition:
            if not self._accepting:
                raise GenerationError(Failure.NOT_READY)
            handle = GenerationHandle(self._cancel, self._wake if self._batch else None)
            if (type(request.max_tokens) is not int
                    or not 1 <= request.max_tokens <= self._limits.max_output_tokens
                    or request.max_tokens >= self.model_info.context_window):
                handle.finish(Failure.TOKEN_LIMIT)
                return handle
            if not self._space() and len(self._waiting) >= self._limits.queue_capacity:
                now = monotonic()
                for work in tuple(self._waiting.values()):
                    if work.request.deadline <= now:
                        self._abort(work, Failure.TIMEOUT)
                if len(self._waiting) >= self._limits.queue_capacity:
                    raise GenerationError(Failure.OVERLOADED)
            work = Work(request, handle, monotonic())
            remaining = request.deadline - work.admitted_at
            if remaining <= 0:
                handle.abort(Failure.TIMEOUT)
                return handle
            handle.arm_deadline(remaining, partial(self._expire, work))
            if self._space():
                self._reserve(work)
            else:
                self._waiting[handle] = work
                if self._metrics is not None:
                    self._metrics.set_queue_depth(len(self._waiting))
            return handle

    def _wake(self) -> None:
        with self._condition:
            self._condition.notify()

    def _expire(self, work: Work) -> None:
        with self._condition:
            remaining = work.request.deadline - monotonic()
            if remaining > 0:
                work.handle.arm_deadline(remaining, partial(self._expire, work))
            else:
                self._abort(work, Failure.TIMEOUT)

    def _cancel(self, handle: GenerationHandle) -> None:
        with self._condition:
            work = self._waiting.get(handle) or self._active.get(handle)
            if work is not None:
                self._abort(work, Failure.CANCELLED)

    def _abort(self, work: Work, failure: Failure) -> None:
        self._remove_waiter(work.handle)
        if work.request.deadline <= monotonic():
            failure = Failure.TIMEOUT
        work.handle.abort(failure)
        self._condition.notify()

    def _remove_waiter(self, handle: GenerationHandle) -> None:
        if self._waiting.pop(handle, None) is not None and self._metrics is not None:
            self._metrics.set_queue_depth(len(self._waiting))

    def stop(self) -> None:
        """Stop admission and signal queued and active work without joining the worker."""
        with self._condition:
            self._stop(Failure.CANCELLED)

    def _stop(self, failure: Failure) -> None:
        self._accepting = False
        for work in (*self._waiting.values(), *self._active.values()):
            self._abort(work, failure)
        self._condition.notify()

    def close(self) -> None:
        """Wait for worker-owned teardown. Call this off the event loop."""
        self.stop()
        self._worker.join()

    def _retire(self, work: Work, outcome: GenerationFinished | Failure) -> None:
        with self._condition:
            if work.request.deadline <= monotonic():
                self._abort(work, Failure.TIMEOUT)
            else:
                work.handle.finish(outcome)
            del self._active[work.handle]
            if outcome is Failure.NOT_READY:
                self._stop(Failure.NOT_READY)
            if not self._active:
                self._sealed = False
            while self._accepting and self._waiting and self._space():
                candidate = next(iter(self._waiting.values()))
                self._remove_waiter(candidate.handle)
                if candidate.request.deadline <= monotonic():
                    self._abort(candidate, Failure.TIMEOUT)
                else:
                    self._reserve(candidate)

    def _next_round(self) -> list[Work]:
        with self._condition:
            while self._accepting:
                if self._active and self._policy.mode == "fixed" and not self._sealed:
                    first = next(iter(self._active.values()))
                    dispatch = first.admitted_at + self._policy.batch_window_ms / 1000
                    delay = min(dispatch, first.request.deadline) - monotonic()
                    if self._space() and delay > 0 and not any(
                        w.handle.cancelled.is_set() for w in self._active.values()
                    ):
                        self._condition.wait(delay)
                        continue
                    self._sealed = True
                ready = [w for w in self._active.values()
                         if w.handle.cancelled.is_set() or w.handle.writable]
                if ready:
                    return ready
                self._condition.wait()
            return []

    def _report_active(self) -> None:
        if self._metrics is not None:
            with self._condition:
                self._metrics.set_active(
                    len(self._active), sum(w.cached_tokens for w in self._active.values()),
                )

    def _serve(self) -> None:
        try:
            while (ready := self._next_round()):
                self._report_active()
                if self._batch is None:
                    self._retire(ready[0], self._execute(ready[0]))
                else:
                    self._batch.iteration(ready)
                self._report_active()
        except BaseException:
            LOGGER.error("The inference worker stopped unexpectedly.")
        finally:
            with self._condition:
                self._stop(Failure.NOT_READY)
                self._active.clear()
            self._report_active()
            self._close_backend()

    def _execute(self, work: Work) -> GenerationFinished | Failure:
        request, handle = work.request, work.handle
        if handle.cancelled.is_set():
            return Failure.CANCELLED
        dispatched_at = monotonic()
        if request.deadline <= dispatched_at:
            return Failure.TIMEOUT
        if self._metrics is not None:
            self._metrics.record_queue_wait(dispatched_at - work.admitted_at)
        try:
            prompt = self._backend.prepare(request.prompt)
            if handle.cancelled.is_set():
                return Failure.CANCELLED
            if request.deadline <= monotonic():
                return Failure.TIMEOUT
            prompt_tokens = prompt.prompt_tokens
            if (
                not 1 <= prompt_tokens <= self._limits.max_prompt_tokens
                or prompt_tokens + request.max_tokens > self.model_info.context_window
            ):
                return Failure.TOKEN_LIMIT

            events = cast(Backend, self._backend).generate(prompt, request.max_tokens, handle.cancelled)
            work.prompt_tokens = prompt_tokens
            try:
                for event in events:
                    if self._metrics is not None:
                        # Count backend work even when a full buffer or disconnect prevents delivery.
                        tokens = (event.usage.completion_tokens if isinstance(event, GenerationFinished)
                                  else event.completion_tokens)
                        if tokens > work.generated:
                            self._metrics.record_step(1, prompt_tokens if not work.generated else 0)
                            work.observe(tokens, monotonic(), self._metrics)
                    if isinstance(event, GenerationFinished):
                        return event
                    if not handle.publish(event):
                        return Failure.CANCELLED
            finally:
                close = getattr(events, "close", None)
                if close is not None:
                    close()
        except GenerationError as error:
            return error.failure
        except Exception:
            return Failure.BACKEND

        return Failure.BACKEND

    def _close_backend(self) -> None:
        try:
            self._backend.close()
        except Exception:
            LOGGER.error("Could not shut down inference. Check backend cleanup.")
