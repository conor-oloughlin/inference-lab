"""Bridge one worker's results to a single asynchronous consumer."""

import asyncio
from collections import deque
from collections.abc import AsyncIterator, Callable
from threading import Condition, Event

from inference_lab.contracts import Failure, GenerationError, GenerationEvent, GenerationFinished, TextDelta

_RESULT_BUFFER_SIZE = 8


class GenerationHandle:
    def __init__(self, discard_waiting: Callable[["GenerationHandle"], None]) -> None:
        self.cancelled = Event()
        self._discard_waiting = discard_waiting
        self._loop = asyncio.get_running_loop()
        self._readable = asyncio.Event()
        self._condition = Condition()
        self._deltas: deque[TextDelta] = deque()
        self._outcome: GenerationFinished | Failure | None = None

    def publish(self, delta: TextDelta) -> bool:
        """Wait on the worker thread for buffer space or cancellation."""
        with self._condition:
            self._condition.wait_for(
                lambda: len(self._deltas) < _RESULT_BUFFER_SIZE or self._outcome is not None
            )
            if self._outcome is not None:
                return False
            self._deltas.append(delta)
            if len(self._deltas) == 1:
                self._loop.call_soon_threadsafe(self._readable.set)
            return True

    def finish(self, outcome: GenerationFinished | Failure) -> None:
        with self._condition:
            if self._outcome is None:
                self._set_outcome(outcome)

    def abort(self, failure: Failure) -> bool:
        with self._condition:
            if self._outcome is not None:
                return False
            self.cancelled.set()
            self._deltas.clear()
            self._set_outcome(failure)
            return True

    def _set_outcome(self, outcome: GenerationFinished | Failure) -> None:
        # Terminal outcomes must get through even when the delta buffer is full.
        self._outcome = outcome
        self._condition.notify()
        self._loop.call_soon_threadsafe(self._readable.set)

    def cancel(self) -> None:
        if self.abort(Failure.CANCELLED):
            self._discard_waiting(self)

    async def __aiter__(self) -> AsyncIterator[GenerationEvent]:
        try:
            while True:
                with self._condition:
                    if self._deltas:
                        event = self._deltas.popleft()
                        self._condition.notify()
                    else:
                        event = self._outcome
                        if event is None:
                            self._readable.clear()
                if event is None:
                    await self._readable.wait()
                elif isinstance(event, Failure):
                    raise GenerationError(event)
                else:
                    yield event
                    if isinstance(event, GenerationFinished):
                        return
        finally:
            self.cancel()
