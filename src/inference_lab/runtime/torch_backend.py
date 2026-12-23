"""Synchronous PyTorch backend with a bounded streaming handoff."""

from collections.abc import Iterator
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread

from inference_lab.contracts import (
    Failure, GenerationError, GenerationEvent, GenerationFinished, ModelInfo, PreparedPrompt,
)

from .generation import generate_tokens

_STREAM_BUFFER_SIZE = 8
_STREAM_POLL_SECONDS = 0.05


class TorchBackend:
    def __init__(self, torch, transformers, model, tokenizer, info: ModelInfo) -> None:
        self._torch = torch
        self._transformers = transformers
        self._model = model
        self._tokenizer = tokenizer
        self._model_info = info
        self._lock = Lock()
        self._active: Event | None = None

    @property
    def model_info(self) -> ModelInfo:
        return self._model_info

    def prepare(self, prompt: str) -> PreparedPrompt:
        with self._lock:
            tokenizer = self._tokenizer
        if tokenizer is None:
            raise GenerationError(Failure.NOT_READY)
        try:
            tokens = tokenizer.encode(
                prompt, add_special_tokens=True, truncation=False, padding=False,
            )
        except Exception:
            raise GenerationError(Failure.BACKEND) from None
        return PreparedPrompt(tuple(tokens))

    def generate(
        self, prompt: PreparedPrompt, max_tokens: int, cancelled: Event,
    ) -> Iterator[GenerationEvent]:
        if cancelled.is_set():
            raise GenerationError(Failure.CANCELLED)
        if (
            max_tokens < 1 or not prompt.token_ids
            or prompt.prompt_tokens + max_tokens > self.model_info.context_window
        ):
            raise GenerationError(Failure.TOKEN_LIMIT)
        stopped = Event()
        with self._lock:
            model, tokenizer = self._model, self._tokenizer
            if model is None or tokenizer is None:
                raise GenerationError(Failure.NOT_READY)
            if self._active is not None:
                raise GenerationError(Failure.OVERLOADED)
            self._active = stopped

        def is_cancelled() -> bool:
            return stopped.is_set() or cancelled.is_set()

        events: Queue[GenerationEvent | GenerationError] = Queue(maxsize=_STREAM_BUFFER_SIZE)

        def publish(event: GenerationEvent | GenerationError) -> None:
            # A producer waiting on a full buffer must still observe an abandoned consumer.
            while not is_cancelled():
                try:
                    events.put(event, timeout=_STREAM_POLL_SECONDS)
                    return
                except Full:
                    continue
            raise GenerationError(Failure.CANCELLED)

        def produce() -> None:
            try:
                if is_cancelled():
                    return
                finished = generate_tokens(
                    self._torch, self._transformers, model, tokenizer, prompt, max_tokens,
                    self.model_info.device, is_cancelled, publish,
                )
                if not is_cancelled():
                    publish(finished)
            except Exception:
                if not is_cancelled():
                    try:
                        publish(GenerationError(Failure.BACKEND))
                    except GenerationError:
                        # Cancellation can race with publishing a producer error.
                        return

        thread = Thread(target=produce, name="inference-lab-generation")
        try:
            try:
                thread.start()
            except RuntimeError:
                raise GenerationError(Failure.BACKEND) from None
            while True:
                if is_cancelled():
                    raise GenerationError(Failure.CANCELLED)
                try:
                    event = events.get(timeout=_STREAM_POLL_SECONDS)
                except Empty:
                    if not thread.is_alive() and events.empty():
                        if is_cancelled():
                            raise GenerationError(Failure.CANCELLED)
                        raise GenerationError(Failure.BACKEND) from None
                    continue
                if is_cancelled():
                    raise GenerationError(Failure.CANCELLED)
                if isinstance(event, GenerationError):
                    raise event
                if isinstance(event, GenerationFinished):
                    finished = event
                    break
                yield event
        finally:
            stopped.set()
            if thread.ident is not None:
                thread.join()
            with self._lock:
                self._active = None
        # Release the model before yielding the terminal event to the scheduler.
        if cancelled.is_set():
            raise GenerationError(Failure.CANCELLED)
        yield finished

    def close(self) -> None:
        with self._lock:
            if self._active is not None:
                self._active.set()
            # An active iterator retains its own references until its producer has stopped.
            self._model = None
            self._tokenizer = None
