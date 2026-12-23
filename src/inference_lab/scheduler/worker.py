"""Admit bounded work and run it on one backend-owning worker."""

import logging
from dataclasses import dataclass
from functools import partial
from threading import Condition, Thread
from time import monotonic

from inference_lab.contracts import (
    Backend, Failure, GenerationError, GenerationFinished, GenerationRequest, MetricsRecorder,
    ScheduledGeneration,
)

from .handle import GenerationHandle

LOGGER = logging.getLogger(__name__)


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
class _Work:
    request: GenerationRequest
    handle: GenerationHandle
    admitted_at: float


class InferenceScheduler:
    """Own one backend from startup through worker shutdown."""

    def __init__(
        self, backend: Backend, limits: SchedulerLimits, *, metrics: MetricsRecorder | None = None,
    ) -> None:
        self._backend = backend
        self._limits = limits
        self._metrics = metrics
        self._condition = Condition()
        self._accepting = True
        self._active: _Work | None = None
        # An insertion-ordered dict gives FIFO dispatch and direct removal on cancellation.
        self._waiting: dict[GenerationHandle, _Work] = {}
        self._worker = Thread(target=self._serve, name="inference-lab-worker")
        try:
            self.model_info = backend.model_info
            self._worker.start()
        except Exception:
            self._close_backend()
            raise

    @property
    def available(self) -> bool:
        with self._condition:
            return self._accepting

    def submit(self, request: GenerationRequest) -> ScheduledGeneration:
        """Reserve capacity immediately from the consumer's event loop."""
        with self._condition:
            if not self._accepting:
                raise GenerationError(Failure.NOT_READY)
            if self._active is not None and len(self._waiting) >= self._limits.queue_capacity:
                # Admission can run before the event loop delivers due timer callbacks.
                now = monotonic()
                for work in tuple(self._waiting.values()):
                    if work.request.deadline <= now:
                        self._abort(work, Failure.TIMEOUT)
                if len(self._waiting) >= self._limits.queue_capacity:
                    raise GenerationError(Failure.OVERLOADED)
            handle = GenerationHandle(self._cancel)
            work = _Work(request, handle, monotonic())
            remaining = request.deadline - work.admitted_at
            if remaining <= 0:
                handle.abort(Failure.TIMEOUT)
                return handle
            handle.arm_deadline(remaining, partial(self._expire, work))
            if self._active is None:
                self._active = work
                self._condition.notify()
            else:
                self._waiting[handle] = work
                if self._metrics is not None:
                    self._metrics.set_queue_depth(len(self._waiting))
            return handle

    def _expire(self, work: _Work) -> None:
        with self._condition:
            remaining = work.request.deadline - monotonic()
            if remaining > 0:
                # The event loop may wake a timer slightly before its deadline.
                work.handle.arm_deadline(remaining, partial(self._expire, work))
            else:
                self._abort(work, Failure.TIMEOUT)

    def _cancel(self, handle: GenerationHandle) -> None:
        with self._condition:
            work = self._waiting.get(handle)
            if work is None:
                work = self._active
                if work is None or work.handle is not handle:
                    return
            self._abort(work, Failure.CANCELLED)

    def _abort(self, work: _Work, failure: Failure) -> None:
        self._remove_waiter(work.handle)
        # A delayed timer should leave an elapsed deadline ahead of a later cancellation.
        if work.request.deadline <= monotonic():
            failure = Failure.TIMEOUT
        work.handle.abort(failure)

    def _remove_waiter(self, handle: GenerationHandle) -> None:
        work = self._waiting.pop(handle, None)
        if work is not None and self._metrics is not None:
            self._metrics.set_queue_depth(len(self._waiting))

    def stop(self) -> None:
        """Stop admission and signal queued and active work without joining the worker."""
        with self._condition:
            self._stop(Failure.CANCELLED)

    def _stop(self, failure: Failure) -> None:
        self._accepting = False
        for work in tuple(self._waiting.values()):
            self._abort(work, failure)
        if self._active is not None:
            self._abort(self._active, failure)
        self._condition.notify()

    def close(self) -> None:
        """Wait for worker-owned teardown. Call this off the event loop."""
        self.stop()
        self._worker.join()

    def _next_work(self) -> _Work | None:
        with self._condition:
            self._condition.wait_for(lambda: self._active is not None or not self._accepting)
            return self._active if self._accepting else None

    def _serve(self) -> None:
        try:
            while (work := self._next_work()) is not None:
                outcome = self._execute(work)
                with self._condition:
                    # Only the worker releases the slot, after generation and iterator cleanup.
                    if work.request.deadline <= monotonic():
                        self._abort(work, Failure.TIMEOUT)
                    else:
                        work.handle.finish(outcome)
                    self._active = None
                    if outcome is Failure.NOT_READY:
                        self._stop(Failure.NOT_READY)
                    while self._waiting:
                        next_work = self._waiting[next(iter(self._waiting))]
                        self._remove_waiter(next_work.handle)
                        if next_work.request.deadline > monotonic():
                            self._active = next_work
                            break
                        self._abort(next_work, Failure.TIMEOUT)
        except BaseException:
            LOGGER.error("The inference worker stopped unexpectedly.")
        finally:
            with self._condition:
                self._stop(Failure.NOT_READY)
                self._active = None
            self._close_backend()

    def _execute(self, work: _Work) -> GenerationFinished | Failure:
        request, handle = work.request, work.handle
        if handle.cancelled.is_set():
            return Failure.CANCELLED
        dispatched_at = monotonic()
        if request.deadline <= dispatched_at:
            return Failure.TIMEOUT
        if self._metrics is not None:
            self._metrics.record_queue_wait(dispatched_at - work.admitted_at)
        if (
            type(request.max_tokens) is not int
            or not 1 <= request.max_tokens <= self._limits.max_output_tokens
        ):
            return Failure.TOKEN_LIMIT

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

            events = self._backend.generate(prompt, request.max_tokens, handle.cancelled)
            observed_tokens = 0
            try:
                for event in events:
                    if self._metrics is not None:
                        # Count backend work even when a full buffer or disconnect prevents delivery.
                        tokens = (event.usage.completion_tokens if isinstance(event, GenerationFinished)
                                  else event.completion_tokens)
                        if tokens > observed_tokens:
                            self._metrics.record_generated_tokens(tokens - observed_tokens)
                            observed_tokens = tokens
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
