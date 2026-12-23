"""HTTP clients and serving setup for completion tests."""

import asyncio
import importlib.util
import json
import socket
import unittest
from contextlib import asynccontextmanager
from pathlib import Path

from inference_lab.metrics import ServingMetrics
from inference_lab.scheduler import InferenceScheduler, SchedulerLimits

if not all(importlib.util.find_spec(name) for name in ("fastapi", "httpx", "uvicorn")):
    raise unittest.SkipTest("Install the api and api-test extras to run HTTP completion tests.")

import httpx
import uvicorn

from inference_lab.api import ServingResources, create_app

WAIT_LIMIT = 5.0
PATH = "/v1/completions"
FIXTURES = Path(__file__).parent / "fixtures" / "http"
VALID_REQUEST = json.loads((FIXTURES / "completion-request.json").read_text())


def completion_app(backend, limits=None):
    metrics = ServingMetrics()

    def initialize():
        scheduler = InferenceScheduler(backend, limits or SchedulerLimits(), metrics=metrics)
        return ServingResources(scheduler.model_info, scheduler.available, scheduler.close, scheduler)

    return create_app(initialize, metrics=metrics)


async def wait_until_ready(client):
    async with asyncio.timeout(WAIT_LIMIT):
        while (await client.get("/health/ready")).status_code != 200:
            await asyncio.sleep(0.01)


@asynccontextmanager
async def app_client(app, *, ready=True):
    async with app.router.lifespan_context(app), httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        if ready:
            await wait_until_ready(client)
        yield client


@asynccontextmanager
async def loopback_client(app):
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, timeout_graceful_shutdown=WAIT_LIMIT))
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        serving = asyncio.create_task(server.serve(sockets=[listener]))
        try:
            async with asyncio.timeout(WAIT_LIMIT):
                while not server.started:
                    if serving.done():
                        await serving
                        raise AssertionError("Uvicorn stopped before it started accepting connections.")
                    await asyncio.sleep(0.01)
            async with httpx.AsyncClient(base_url=base_url, trust_env=False, timeout=WAIT_LIMIT) as client:
                await wait_until_ready(client)
                yield client
        finally:
            server.should_exit = True
            await asyncio.wait_for(serving, WAIT_LIMIT)
