"""Synchronous PyTorch backend for one local causal language model."""

import re
from collections.abc import Callable, Iterator
from importlib import import_module
from pathlib import Path
from queue import Empty, Full, Queue
from threading import Event, Lock, Thread
from typing import Literal

from inference_lab.config import Device, HubCheckpoint, LocalCheckpoint, ModelConfig, Precision
from inference_lab.contracts import (
    Backend,
    Failure,
    GenerationError,
    GenerationEvent,
    GenerationFinished,
    ModelInfo,
    PreparedPrompt,
    TextDelta,
    Usage,
)

_HUB_ARTIFACTS = (
    "config.json", "generation_config.json", "tokenizer*", "vocab.*", "merges.txt",
    "added_tokens.json", "special_tokens_map.json", "*.model", "*.tiktoken",
    "*.safetensors", "*.safetensors.index.json",
)
_HUB_REVISION = re.compile(r"[a-f0-9]{40}")
# Transformers uses enormous placeholder values when the tokenizer has no known limit.
_TOKENIZER_LIMIT_SENTINEL = 10**20
_STREAM_BUFFER_SIZE = 8
_STREAM_POLL_SECONDS = 0.05


class ModelLoadError(RuntimeError):
    """The configured model could not be initialized with the requested settings."""


def load_backend(config: ModelConfig) -> Backend:
    """Load a single model before publishing its effective runtime information."""
    try:
        torch = import_module("torch")
        transformers = import_module("transformers")
    except ImportError:
        raise ModelLoadError("Install the runtime dependencies from requirements/runtime.txt.") from None

    if config.device == Device.MPS and not torch.backends.mps.is_available():
        raise ModelLoadError(
            'MPS is unavailable. Check the macOS and PyTorch installation or set model.device = "cpu".'
        )
    precision = _resolve_precision(config.device, config.precision)
    source, revision = _checkpoint(config.source)
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            source, trust_remote_code=config.trust_remote_code, local_files_only=True,
        )
        model = transformers.AutoModelForCausalLM.from_pretrained(
            source,
            trust_remote_code=config.trust_remote_code,
            local_files_only=True,
            use_safetensors=True,
            dtype=getattr(torch, precision.value),
        )
        model = model.to(config.device.value).eval()
        context_window = _resolve_context(model.config, tokenizer, config.max_context_tokens)
        # Report loaded values rather than echoing what the operator requested.
        parameter = next(model.parameters())
        info = ModelInfo(
            alias=config.public_alias,
            revision=revision,
            device=parameter.device.type,
            precision=str(parameter.dtype).removeprefix("torch."),
            context_window=context_window,
        )
    except ModelLoadError:
        raise
    except Exception:
        raise ModelLoadError(
            "Could not initialize the causal model. Check its tokenizer and safetensors "
            "artifacts and the selected device and precision."
        ) from None
    return _TorchBackend(torch, transformers, model, tokenizer, info)


def _resolve_precision(device: Device, setting: Precision) -> Precision:
    if device == Device.CPU and setting == Precision.FLOAT16:
        raise ModelLoadError('Use "auto" or "float32" precision with CPU inference.')
    if setting == Precision.AUTO:
        return Precision.FLOAT16 if device == Device.MPS else Precision.FLOAT32
    return setting


def _checkpoint(source: HubCheckpoint | LocalCheckpoint) -> tuple[str, str | None]:
    if isinstance(source, LocalCheckpoint):
        if not source.path.is_dir():
            raise ModelLoadError("The local checkpoint is missing or is not a directory.")
        return str(source.path), None

    try:
        hub = import_module("huggingface_hub")
        snapshot = Path(hub.snapshot_download(
            repo_id=source.model_id, revision=source.revision, allow_patterns=_HUB_ARTIFACTS,
        ))
    except Exception:
        raise ModelLoadError(
            "Could not resolve the Hub checkpoint. Check its model ID, revision, access, and network."
        ) from None
    # snapshot_download returns the cache directory for one immutable revision.
    revision = snapshot.name if _HUB_REVISION.fullmatch(snapshot.name) else None
    if revision is None:
        raise ModelLoadError("The model cache did not provide an immutable Hub revision.")
    return str(snapshot), revision


def _resolve_context(model_config, tokenizer, cap: int | None) -> int:
    limits = [
        getattr(model_config, "max_position_embeddings", None),
        getattr(tokenizer, "model_max_length", None),
    ]
    valid = [limit for limit in limits if type(limit) is int and 0 < limit < _TOKENIZER_LIMIT_SENTINEL]
    if not valid:
        raise ModelLoadError("The checkpoint does not declare a supported context window.")
    if cap is not None:
        valid.append(cap)
    return min(valid)


class _TorchBackend:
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
                finished = self._generate(
                    model, tokenizer, prompt, max_tokens, is_cancelled, publish,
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

    def _generate(
        self,
        model,
        tokenizer,
        prompt: PreparedPrompt,
        max_tokens: int,
        is_cancelled: Callable[[], bool],
        publish: Callable[[GenerationEvent], None],
    ) -> GenerationFinished:
        torch = self._torch
        transformers = self._transformers

        class StopWhenCancelled(transformers.StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return torch.full(
                    (input_ids.shape[0],), is_cancelled(),
                    device=input_ids.device, dtype=torch.bool,
                )

        class CountedTextStreamer(transformers.TextStreamer):
            def __init__(self):
                super().__init__(
                    tokenizer, skip_prompt=True, skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                self.token_ids: list[int] = []
                self._prompt_pending = True
                self._published_tokens = 0

            def put(self, value):
                # Transformers sends the original prompt before sending generated tokens.
                if self._prompt_pending:
                    self._prompt_pending = False
                else:
                    self.token_ids.extend(value.reshape(-1).tolist())
                super().put(value)

            def on_finalized_text(self, text: str, stream_end: bool = False) -> None:
                count = len(self.token_ids)
                if text or count != self._published_tokens:
                    publish(TextDelta(text, count))
                    self._published_tokens = count

        streamer = CountedTextStreamer()
        eos = model.generation_config.eos_token_id
        eos_ids = (eos,) if isinstance(eos, int) else tuple(eos or ())
        pad = model.generation_config.pad_token_id
        if pad is None and eos_ids:
            pad = eos_ids[0]
        generation_config = transformers.GenerationConfig(
            max_new_tokens=max_tokens, do_sample=False, num_beams=1, use_cache=True,
            bos_token_id=model.generation_config.bos_token_id,
            eos_token_id=eos, pad_token_id=pad, return_dict_in_generate=False,
        )

        input_ids = torch.tensor(
            [prompt.token_ids], device=self.model_info.device, dtype=torch.long,
        )
        with torch.inference_mode():
            result = model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                generation_config=generation_config,
                streamer=streamer,
                stopping_criteria=transformers.StoppingCriteriaList([StopWhenCancelled()]),
            )
        tokens = result[0, prompt.prompt_tokens:].tolist()
        if is_cancelled():
            raise GenerationError(Failure.CANCELLED)
        if tokens != streamer.token_ids:
            raise GenerationError(Failure.BACKEND)
        reason: Literal["stop", "length"] = "stop" if tokens and tokens[-1] in eos_ids else "length"
        if len(tokens) > max_tokens or (reason == "length" and len(tokens) != max_tokens):
            raise GenerationError(Failure.BACKEND)
        return GenerationFinished(reason, Usage(prompt.prompt_tokens, len(tokens)))

    def close(self) -> None:
        with self._lock:
            if self._active is not None:
                self._active.set()
            # An active iterator retains its own references until its producer has stopped.
            self._model = None
            self._tokenizer = None
