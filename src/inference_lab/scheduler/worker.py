"""Admit bounded work and run it on one backend-owning worker."""

import logging
from dataclasses import dataclass
from threading import Condition, Thread
from time import monotonic

from inference_lab.contracts import (
    Backend, Failure, GenerationError, GenerationFinished, GenerationRequest, ScheduledGeneration,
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


class InferenceScheduler:
    """Own one backend from startup through worker shutdown."""

    def __init__(self, backend: Backend, limits: SchedulerLimits) -> None:
        self._backend = backend
        self._limits = limits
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
                raise GenerationError(Failure.OVERLOADED)
            handle = GenerationHandle(self._discard_waiting)
            work = _Work(request, handle)
            if self._active is None:
                self._active = work
                self._condition.notify()
            else:
                self._waiting[handle] = work
            return handle

    def _discard_waiting(self, handle: GenerationHandle) -> None:
        with self._condition:
            self._waiting.pop(handle, None)

    def stop(self) -> None:
        """Stop admission and signal queued and active work without joining the worker."""
        with self._condition:
            self._stop(Failure.CANCELLED)

    def _stop(self, failure: Failure) -> None:
        self._accepting = False
        for work in self._waiting.values():
            work.handle.abort(failure)
        self._waiting.clear()
        if self._active is not None:
            self._active.handle.abort(failure)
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
                    self._active = None
                    if outcome is Failure.NOT_READY:
                        self._stop(Failure.NOT_READY)
                    if self._waiting:
                        self._active = self._waiting.pop(next(iter(self._waiting)))
                    work.handle.finish(outcome)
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
        if request.deadline <= monotonic():
            return Failure.TIMEOUT
        if (
            type(request.max_tokens) is not int
            or not 1 <= request.max_tokens <= self._limits.max_output_tokens
        ):
            return Failure.TOKEN_LIMIT

        try:
            prompt = self._backend.prepare(request.prompt)
            if handle.cancelled.is_set():
                return Failure.CANCELLED
            prompt_tokens = prompt.prompt_tokens
            if (
                not 1 <= prompt_tokens <= self._limits.max_prompt_tokens
                or prompt_tokens + request.max_tokens > self.model_info.context_window
            ):
                return Failure.TOKEN_LIMIT

            events = self._backend.generate(prompt, request.max_tokens, handle.cancelled)
            try:
                for event in events:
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
