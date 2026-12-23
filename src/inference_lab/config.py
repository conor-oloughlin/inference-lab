"""Read and validate operator-provided model configuration."""

import re
import tomllib
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Literal

class Device(StrEnum):
    CPU = "cpu"
    MPS = "mps"


class Precision(StrEnum):
    AUTO = "auto"
    FLOAT32 = "float32"
    FLOAT16 = "float16"


DEFAULT_LOCAL_ALIAS = "local-model"
_MODEL_KEYS = {
    "id", "path", "revision", "device", "trust_remote_code",
    "alias", "precision", "max_context_tokens",
}
_HUB_ID = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*/)?[A-Za-z0-9_][A-Za-z0-9_.-]*")


class ConfigError(ValueError):
    """The configuration file could not be read or contains invalid settings."""


@dataclass(frozen=True)
class HubCheckpoint:
    model_id: str
    revision: str | None = None


@dataclass(frozen=True)
class LocalCheckpoint:
    path: Path


@dataclass(frozen=True)
class ModelConfig:
    source: HubCheckpoint | LocalCheckpoint
    device: Device
    alias: str | None = None
    precision: Precision = Precision.AUTO
    max_context_tokens: int | None = None
    trust_remote_code: Literal[False] = field(init=False, default=False)

    @property
    def public_alias(self) -> str:
        if self.alias is not None:
            return self.alias
        if isinstance(self.source, HubCheckpoint):
            return self.source.model_id
        return DEFAULT_LOCAL_ALIAS


def load_config(path: str | Path) -> ModelConfig:
    """Read a TOML file without opening or downloading any checkpoints."""
    config_path = Path(path).absolute()
    try:
        with config_path.open("rb") as config_file:
            document = tomllib.load(config_file)
    except (OSError, tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise ConfigError(f"Could not read configuration {config_path}: {error}") from error

    _reject_unknown_keys(document, {"model"}, "")
    model = document.get("model")
    if not isinstance(model, dict):
        raise ConfigError("Add a [model] table to the configuration.")
    _reject_unknown_keys(model, _MODEL_KEYS, "model.")

    try:
        device = Device(model.get("device"))
    except ValueError:
        choices = ", ".join(Device)
        raise ConfigError(f"Set model.device to one of: {choices}.") from None
    try:
        precision = Precision(model.get("precision", Precision.AUTO))
    except ValueError:
        choices = ", ".join(Precision)
        raise ConfigError(f"Set model.precision to one of: {choices}.") from None
    if device is Device.CPU and precision is Precision.FLOAT16:
        raise ConfigError('For model.device = "cpu", use model.precision = "auto" or "float32".')

    alias = _model_text(model, "alias") if "alias" in model else None
    if alias is not None and (alias != alias.strip() or not alias.isprintable()):
        raise ConfigError("Set model.alias to printable text without surrounding whitespace.")
    context_cap = model.get("max_context_tokens")
    if context_cap is not None and (type(context_cap) is not int or context_cap < 1):
        raise ConfigError("Set model.max_context_tokens to a positive integer.")
    if model.get("trust_remote_code", False) is not False:
        raise ConfigError("Set model.trust_remote_code to false or omit it.")

    if ("id" in model) == ("path" in model):
        raise ConfigError("Set exactly one of model.id or model.path.")

    if "id" in model:
        model_id = _model_text(model, "id")
        if not _HUB_ID.fullmatch(model_id):
            raise ConfigError(
                'Set model.id to a Hugging Face repository ID such as "organization/model".'
            )
        revision = _model_text(model, "revision") if "revision" in model else None
        source = HubCheckpoint(model_id, revision)
    else:
        if "revision" in model:
            raise ConfigError("Remove model.revision when using model.path.")
        # Resolve relative paths from the profile so launching from another directory works.
        checkpoint_path = config_path.parent / _model_text(model, "path")
        if not checkpoint_path.is_absolute():
            raise ConfigError("Set model.path to an absolute path or one relative to the profile.")
        source = LocalCheckpoint(checkpoint_path)

    return ModelConfig(
        source=source,
        device=device,
        alias=alias,
        precision=precision,
        max_context_tokens=context_cap,
    )


def _reject_unknown_keys(
    values: dict[str, object], allowed: set[str], prefix: str
) -> None:
    unknown_keys = values.keys() - allowed
    if unknown_keys:
        names = ", ".join(f"{prefix}{key}" for key in sorted(unknown_keys))
        choices = ", ".join(f"{prefix}{key}" for key in sorted(allowed))
        raise ConfigError(f"Unknown setting(s): {names}. Use these settings: {choices}.")


def _model_text(model: dict[str, object], key: str) -> str:
    value = model[key]
    if not isinstance(value, str) or not value.strip() or "\x00" in value:
        raise ConfigError(f"Set model.{key} to a non-empty text value.")
    return value
