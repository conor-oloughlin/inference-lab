"""Serving state published on the application event loop."""

import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum

from inference_lab.contracts import ModelInfo, Scheduler
from inference_lab.scheduler import InferenceScheduler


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
    scheduler: Scheduler | None = None

    @property
    def ready_model(self) -> RegisteredModel | None:
        return self.model if self.phase is ServingPhase.READY else None


@dataclass(frozen=True, slots=True)
class ServingResources:
    """The loaded model, initial worker availability, and owned teardown."""

    model_info: ModelInfo
    worker_available: bool
    close: Callable[[], None]
    scheduler: InferenceScheduler | None = None


class ServingState:
    """Publish immutable snapshots from the application event loop."""

    def __init__(self) -> None:
        self._snapshot = ServingSnapshot(ServingPhase.STARTING)
        self._scheduler: InferenceScheduler | None = None

    @property
    def snapshot(self) -> ServingSnapshot:
        if (
            self._snapshot.phase is ServingPhase.READY
            and self._scheduler is not None
            and not self._scheduler.available
        ):
            self.set_worker_available(False)
        return self._snapshot

    def register(self, resources: ServingResources) -> None:
        if self._snapshot.phase is ServingPhase.STOPPING:
            return
        self._scheduler = resources.scheduler
        model = RegisteredModel(resources.model_info, int(time.time()))
        self._publish_availability(resources.worker_available, model)

    def set_worker_available(self, available: bool) -> None:
        """Update worker health independently of the queue's capacity."""
        if self._snapshot.phase is ServingPhase.STOPPING:
            return
        self._publish_availability(available, self._snapshot.model)

    def begin_shutdown(self) -> None:
        self._snapshot = ServingSnapshot(ServingPhase.STOPPING)
        if self._scheduler is not None:
            self._scheduler.stop()
            self._scheduler = None

    def _publish_availability(self, available: bool, model: RegisteredModel | None) -> None:
        phase = ServingPhase.READY if available and model is not None else ServingPhase.UNAVAILABLE
        scheduler = self._scheduler if phase is ServingPhase.READY else None
        self._snapshot = ServingSnapshot(phase, model, scheduler)
