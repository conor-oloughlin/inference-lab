"""HTTP probes and lifecycle for one local inference service."""

import asyncio
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from enum import StrEnum
from http import HTTPStatus

from fastapi import FastAPI, Request, Response

from inference_lab.contracts import Failure, ModelInfo

LOGGER = logging.getLogger(__name__)
NOT_READY_STATUS = "not_ready"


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


async def _initialize(
    serving: ServingState, initialize: Callable[[], ServingResources]
) -> ServingResources | None:
    try:
        resources = await asyncio.to_thread(initialize)
    except Exception:
        # Initializer errors can contain local paths or credentials.
        LOGGER.error("Could not start inference. Check the model profile and worker setup.")
        serving.set_worker_available(False)
        return None
    serving.register(resources)
    return resources


async def _finish_startup_and_close(startup: asyncio.Task[ServingResources | None]) -> None:
    resources = await startup
    if resources is not None:
        try:
            await asyncio.to_thread(resources.close)
        except Exception:
            LOGGER.error("Could not shut down inference. Check backend and worker cleanup.")


def create_app(initialize: Callable[[], ServingResources] | None = None) -> FastAPI:
    """Create the probe API. Without an initializer, the process is live but remains unready."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        serving = ServingState()
        app.state.serving = serving
        if initialize is None:
            serving.set_worker_available(False)
            startup = None
        else:
            startup = asyncio.create_task(_initialize(serving, initialize))

        try:
            yield
        finally:
            serving.begin_shutdown()
            if startup is not None:
                # Cancelling an await cannot stop a synchronous model load. Retain
                # ownership until a late result can be closed on this shutdown path.
                cleanup = asyncio.create_task(_finish_startup_and_close(startup))
                interrupted = False
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        interrupted = True
                cleanup.result()
                if interrupted:
                    raise asyncio.CancelledError

    app = FastAPI(title="Inference Lab", lifespan=lifespan)

    @app.get("/health/live")
    async def liveness() -> dict:
        return {"status": "live"}

    @app.get("/health/ready")
    async def readiness(request: Request, response: Response) -> dict:
        if request.app.state.serving.snapshot.ready_model is None:
            response.status_code = HTTPStatus.SERVICE_UNAVAILABLE
            return {"status": NOT_READY_STATUS}
        return {"status": ServingPhase.READY.value}

    @app.get("/v1/models")
    async def models(request: Request, response: Response) -> dict:
        model = request.app.state.serving.snapshot.ready_model
        if model is None:
            response.status_code = HTTPStatus.SERVICE_UNAVAILABLE
            return {
                "error": {
                    "message": "The model or inference worker is not ready.",
                    "type": "server_error",
                    "code": Failure.NOT_READY.value,
                    "param": None,
                }
            }
        return {
            "object": "list",
            "data": [
                {
                    "id": model.info.alias,
                    "object": "model",
                    "created": model.created,
                    "owned_by": "local",
                }
            ],
        }

    return app
