"""Create the serving API and connect its lifecycle."""

from collections.abc import Callable

from fastapi import FastAPI

from inference_lab.metrics import ServingMetrics

from .completions import router as completions_router
from .lifecycle import create_lifespan
from .metrics import router as metrics_router
from .probes import router as probes_router
from .state import ServingResources


def create_app(
    initialize: Callable[[], ServingResources] | None = None, *, metrics: ServingMetrics | None = None,
) -> FastAPI:
    """Create the serving API. Without an initializer, the process is live but remains unready."""
    app = FastAPI(title="Inference Lab", lifespan=create_lifespan(initialize))
    app.state.metrics = metrics if metrics is not None else ServingMetrics()
    app.include_router(probes_router)
    app.include_router(completions_router)
    app.include_router(metrics_router)
    return app
