"""Serve the optional browser lab and its aggregate metrics feed."""

from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

DEFAULT_LAB_DIST = Path(__file__).resolve().parents[3] / "frontend" / "dist"
_NO_STORE = {"Cache-Control": "no-store"}


def mount_lab(app: FastAPI, dist: Path) -> None:
    """Expose the metrics feed even when the frontend build is absent."""
    index = dist / "index.html"
    assets = dist / "assets"

    @app.get("/api/lab/metrics")
    async def lab_metrics(request: Request) -> JSONResponse:
        snapshot = request.app.state.metrics.snapshot()
        timings = {}
        for name in ("request_duration_seconds", "queue_wait_seconds", "first_token_seconds", "inter_token_seconds"):
            duration = getattr(snapshot, name)
            timings[name] = {"count": duration.count, "sum_seconds": duration.sum_seconds}
        return JSONResponse(
            {
                "schema_version": 1,
                "instance_id": snapshot.instance_id,
                "started_at": snapshot.started_at.isoformat(),
                "collected_at": snapshot.collected_at.isoformat(),
                "queue_depth": snapshot.queue_depth,
                "request_outcomes": dict(snapshot.request_outcomes),
                "generated_tokens_total": snapshot.generated_tokens_total,
                "engine": asdict(snapshot.engine),
                **timings,
            },
            headers=_NO_STORE,
        )

    if index.is_file() and assets.is_dir():
        app.mount("/lab/assets", StaticFiles(directory=assets), name="lab-assets")

        @app.get("/lab", include_in_schema=False)
        @app.get("/lab/", include_in_schema=False)
        async def lab_page() -> FileResponse:
            return FileResponse(index, headers=_NO_STORE)
    else:
        @app.get("/lab", include_in_schema=False)
        @app.get("/lab/", include_in_schema=False)
        async def lab_build_required() -> HTMLResponse:
            return HTMLResponse(
                '<!doctype html><html lang="en"><meta charset="utf-8">'
                '<meta name="viewport" content="width=device-width, initial-scale=1">'
                '<title>Build the Performance Lab</title>'
                '<main><h1>Build the Performance Lab</h1>'
                '<p>From the repository root, build the browser app and restart the server.</p>'
                '<pre>npm --prefix frontend ci\nnpm --prefix frontend run build</pre>'
                '</main></html>',
                status_code=503,
                headers=_NO_STORE,
            )
