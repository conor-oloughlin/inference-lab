"""Create the serving API and connect its lifecycle."""

from collections.abc import Callable
from pathlib import Path

from fastapi import FastAPI

from inference_lab.metrics import ServingMetrics

from .completions import router as completions_router
from .lab import DEFAULT_LAB_DIST, mount_lab
from .lifecycle import create_lifespan
from .metrics import router as metrics_router
from .probes import router as probes_router
from .state import ServingResources


def create_app(
    initialize: Callable[[], ServingResources] | None = None,
    *,
    metrics: ServingMetrics | None = None,
    lab_dist: Path = DEFAULT_LAB_DIST,
    max_request_bytes: int = 1048576,
) -> FastAPI:
    """Create the serving API. Without an initializer, the process is live but remains unready."""
    if type(max_request_bytes) is not int or max_request_bytes < 1:
        raise ValueError("Request byte limit must be a positive integer.")
    app = FastAPI(title="Inference Lab", lifespan=create_lifespan(initialize))
    app.state.max_request_bytes = max_request_bytes
    app.state.metrics = metrics if metrics is not None else ServingMetrics()
    app.include_router(probes_router)
    app.include_router(completions_router)
    app.include_router(metrics_router)
    mount_lab(app, lab_dist)
    return app
