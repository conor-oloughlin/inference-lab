"""Load a configured causal model and resolve its effective settings."""

import re
from importlib import import_module
from pathlib import Path

from inference_lab.config import Device, HubCheckpoint, LocalCheckpoint, ModelConfig, Precision
from inference_lab.contracts import Backend, ModelInfo

from .errors import ModelLoadError
from .step_backend import TorchStepBackend
from .torch_backend import TorchBackend

_HUB_ARTIFACTS = (
    "config.json", "generation_config.json", "tokenizer*", "vocab.*", "merges.txt",
    "added_tokens.json", "special_tokens_map.json", "*.model", "*.tiktoken",
    "*.safetensors", "*.safetensors.index.json",
)
_HUB_REVISION = re.compile(r"[a-f0-9]{40}")
# Transformers uses enormous placeholder values when the tokenizer has no known limit.
_TOKENIZER_LIMIT_SENTINEL = 10**20


def load_backend(config: ModelConfig) -> Backend:
    """Load a single model before publishing its effective runtime information."""
    return TorchBackend(*_load(config))


def load_step_backend(config: ModelConfig, capacity: int) -> TorchStepBackend:
    """Load one model with preallocated per-sequence KV storage."""
    return TorchStepBackend(*_load(config), capacity)


def _load(config: ModelConfig):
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
    return torch, transformers, model, tokenizer, info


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
