"""Create the probe API and connect its lifecycle."""

from collections.abc import Callable

from fastapi import FastAPI

from .lifecycle import create_lifespan
from .probes import router
from .state import ServingResources


def create_app(initialize: Callable[[], ServingResources] | None = None) -> FastAPI:
    """Create the probe API. Without an initializer, the process is live but remains unready."""
    app = FastAPI(title="Inference Lab", lifespan=create_lifespan(initialize))
    app.include_router(router)
    return app
