"""Serving state published on the application event loop."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from inference_lab.contracts import ModelInfo


class ServingPhase(StrEnum):
    STARTING = "starting"
    READY = "ready"
    UNAVAILABLE = "unavailable"
    STOPPING = "stopping"


@dataclass(frozen=True, slots=True)
class RegisteredModel:
    info: ModelInfo
    created: int


@dataclass(frozen=True, slots=True)
class ServingSnapshot:
    phase: ServingPhase
    model: RegisteredModel | None = None

    @property
    def ready_model(self) -> RegisteredModel | None:
        return self.model if self.phase is ServingPhase.READY else None


@dataclass(frozen=True, slots=True)
class ServingResources:
    """The loaded model, initial worker availability, and owned teardown."""

    model_info: ModelInfo
    worker_available: bool
    close: Callable[[], None]


class ServingState:
    """Publish immutable snapshots from the application event loop."""

    def __init__(self) -> None:
        self._snapshot = ServingSnapshot(ServingPhase.STARTING)

    @property
    def snapshot(self) -> ServingSnapshot:
        return self._snapshot

    def register(self, resources: ServingResources) -> None:
        if self._snapshot.phase is ServingPhase.STOPPING:
            return
        model = RegisteredModel(resources.model_info, int(time.time()))
        self._publish_availability(resources.worker_available, model)

    def set_worker_available(self, available: bool) -> None:
        """Update worker health independently of the queue's capacity."""
        if self._snapshot.phase is ServingPhase.STOPPING:
            return
        self._publish_availability(available, self._snapshot.model)

    def begin_shutdown(self) -> None:
        self._snapshot = ServingSnapshot(ServingPhase.STOPPING)

    def _publish_availability(self, available: bool, model: RegisteredModel | None) -> None:
        phase = ServingPhase.READY if available and model is not None else ServingPhase.UNAVAILABLE
        self._snapshot = ServingSnapshot(phase, model)
