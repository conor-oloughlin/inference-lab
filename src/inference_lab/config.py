"""Read and validate operator-provided model configuration."""

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

Device = Literal["cpu", "mps"]
_MODEL_KEYS = {"id", "path", "revision", "device", "trust_remote_code"}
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
    trust_remote_code: Literal[False] = field(init=False, default=False)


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

    device = model.get("device")
    if device != "cpu" and device != "mps":
        raise ConfigError('Set model.device to "cpu" or "mps".')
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
        return ModelConfig(source=HubCheckpoint(model_id, revision), device=device)

    if "revision" in model:
        raise ConfigError("Remove model.revision when using model.path.")

    # Resolve relative paths from the profile so launching from a different directory works.
    checkpoint_path = config_path.parent / _model_text(model, "path")
    if not checkpoint_path.is_absolute():
        raise ConfigError("Set model.path to an absolute path or one relative to the profile.")
    return ModelConfig(source=LocalCheckpoint(checkpoint_path), device=device)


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
