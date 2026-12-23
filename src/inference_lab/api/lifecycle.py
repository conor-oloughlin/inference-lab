"""Manage asynchronous startup and shutdown of serving resources."""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .state import ServingResources, ServingState

LOGGER = logging.getLogger("inference_lab.api")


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


def create_lifespan(initialize: Callable[[], ServingResources] | None):
    """Own startup and cleanup for one application instance."""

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

    return lifespan
