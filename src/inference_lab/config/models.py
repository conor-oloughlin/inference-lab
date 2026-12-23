"""Typed operator model settings."""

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
