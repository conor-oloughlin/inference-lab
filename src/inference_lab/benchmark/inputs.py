"""Load the fixed workload and operator-supplied serving metadata."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path


class BenchmarkInputError(ValueError):
    """A benchmark input is invalid."""


@dataclass(frozen=True)
class Workload:
    name: str
    prompts: tuple[str, ...]
    max_tokens: int
    sha256: str


@dataclass(frozen=True)
class ServingMetadata:
    checkpoint_id: str | None = None
    revision: str | None = None
    hardware: str | None = None
    backend: str | None = None
    device: str | None = None
    precision: str | None = None
    software_versions: dict[str, str] | None = None


def _read_object(path: Path, label: str) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise BenchmarkInputError(f"{label} must be a UTF-8 JSON file.") from None
    if not isinstance(data, dict):
        raise BenchmarkInputError(f"{label} must be a JSON object.")
    return raw, data


def _has_text(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def load_workload(path: Path) -> Workload:
    raw, data = _read_object(path, "Workload")
    if data.keys() != {"name", "prompts", "max_tokens"}:
        raise BenchmarkInputError("Workload must contain name, prompts, and max_tokens.")
    name, prompts, max_tokens = data["name"], data["prompts"], data["max_tokens"]
    if not _has_text(name):
        raise BenchmarkInputError("Workload name must contain text.")
    if not isinstance(prompts, list) or not prompts or not all(_has_text(prompt) for prompt in prompts):
        raise BenchmarkInputError("Workload prompts must be a non-empty list of non-blank strings.")
    if type(max_tokens) is not int or max_tokens < 1:
        raise BenchmarkInputError("Workload max_tokens must be a positive integer.")
    return Workload(name, tuple(prompts), max_tokens, hashlib.sha256(raw).hexdigest())


def load_serving_metadata(path: Path | None) -> ServingMetadata:
    if path is None:
        return ServingMetadata()
    _, data = _read_object(path, "Serving metadata")
    text_fields = {"checkpoint_id", "revision", "hardware", "backend", "device", "precision"}
    if data.keys() - (text_fields | {"software_versions"}):
        raise BenchmarkInputError("Serving metadata contains unsupported fields.")
    for name in sorted(text_fields & data.keys()):
        value = data[name]
        if value is not None and not _has_text(value):
            raise BenchmarkInputError(f"Serving metadata {name} must be a non-blank string or null.")
    versions = data.get("software_versions")
    if versions is not None and (
        not isinstance(versions, dict)
        or not all(_has_text(name) and _has_text(value) for name, value in versions.items())
    ):
        raise BenchmarkInputError("Serving metadata software_versions must map names to versions or be null.")
    return ServingMetadata(**data)
