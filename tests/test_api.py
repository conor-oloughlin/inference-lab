import asyncio
import importlib.util
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import Mock, patch

from fake_backend import FakeBackend
from inference_lab.config import Device
from inference_lab.contracts import Failure, GenerationError, GenerationRequest, ModelInfo

if not all(importlib.util.find_spec(name) for name in ("fastapi", "httpx", "uvicorn")):
    raise unittest.SkipTest("Install the api and api-test extras to run HTTP probe tests.")

import httpx
from fastapi import FastAPI

from inference_lab.api import ServingPhase, ServingResources, create_app
from inference_lab.server import main

WAIT_LIMIT = 3.0
TEST_MODEL = ModelInfo("demo-model", "private-revision", "mps", "float16", 512)

UNREADY_ERROR = {
    "error": {
        "message": "The model or inference worker is not ready.",
        "type": "server_error",
        "code": "model_not_ready",
        "param": None,
    }
}


@asynccontextmanager
async def client_for(app: FastAPI):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client


async def wait_for_phase(app: FastAPI, phase: ServingPhase):
    async def check():
        while app.state.serving.snapshot.phase is not phase:
            await asyncio.sleep(0.001)

    await asyncio.wait_for(check(), timeout=WAIT_LIMIT)


async def fetch(client: httpx.AsyncClient, path: str) -> httpx.Response:
    return await asyncio.wait_for(client.get(path), timeout=WAIT_LIMIT)


def configured_app(load_backend, *server_args):
    profile = Path(__file__).resolve().parents[1] / "configs" / "smollm2-135m.toml"
    with (
        patch("inference_lab.runtime.load_backend", side_effect=load_backend),
        patch("uvicorn.run") as serve,
    ):
        main(["--model-config", str(profile), "--queue-capacity", "1", *server_args])
    serve.assert_called_once()
    return serve.call_args.args[0]


def submit(scheduler, prompt):
    return scheduler.submit(GenerationRequest(prompt, prompt, 2, monotonic() + WAIT_LIMIT * 2))


async def collect(handle):
    return [event async for event in handle]


class ProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_server_applies_device_override_to_the_loaded_profile(self):
        load_backend = Mock(return_value=FakeBackend())
        app = configured_app(load_backend, "--device", "cpu")

        async with app.router.lifespan_context(app):
            await wait_for_phase(app, ServingPhase.READY)

        config = load_backend.call_args.args[0]
        self.assertEqual(config.device, Device.CPU)
        self.assertEqual(config.public_alias, "smollm2-135m")

    async def assert_unready(self, client):
        ready = await fetch(client, "/health/ready")
        models = await fetch(client, "/v1/models")
        self.assertEqual((ready.status_code, ready.json()), (503, {"status": "not_ready"}))
        self.assertEqual((models.status_code, models.json()), (503, UNREADY_ERROR))

    async def test_probes_respond_while_model_load_is_blocked(self):
        started = Event()
        release = Event()
        close = Mock()

        def initialize():
            started.set()
            if not release.wait(WAIT_LIMIT * 2):
                raise RuntimeError("the test did not release the model load")
            return ServingResources(TEST_MODEL, True, close)

        app = create_app(initialize)
        async with app.router.lifespan_context(app), client_for(app) as client:
            try:
                self.assertTrue(await asyncio.to_thread(started.wait, WAIT_LIMIT))
                live = await fetch(client, "/health/live")
                self.assertEqual((live.status_code, live.json()), (200, {"status": "live"}))
                await self.assert_unready(client)
                self.assertFalse(release.is_set())
            finally:
                release.set()
            await wait_for_phase(app, ServingPhase.READY)
        close.assert_called_once()

    async def test_model_discovery_uses_current_registration(self):
        register_time = 1760000000
        close = Mock()
        app = create_app(lambda: ServingResources(TEST_MODEL, True, close))
        with patch("inference_lab.api.state.time.time", return_value=register_time):
            async with app.router.lifespan_context(app), client_for(app) as client:
                await wait_for_phase(app, ServingPhase.READY)
                ready = await fetch(client, "/health/ready")
                models = await fetch(client, "/v1/models")
                self.assertEqual((ready.status_code, ready.json()), (200, {"status": "ready"}))
                self.assertEqual(models.status_code, 200)
                self.assertEqual(models.json(), {
                    "object": "list",
                    "data": [
                        {"id": TEST_MODEL.alias, "object": "model",
                         "created": register_time, "owned_by": "local"}
                    ],
                })
                with patch("inference_lab.api.state.time.time", return_value=register_time + 300):
                    repeat = await fetch(client, "/v1/models")
                self.assertEqual(repeat.json(), models.json())
                self.assertEqual(
                    app.state.serving.snapshot.ready_model.info.alias, models.json()["data"][0]["id"]
                )
        close.assert_called_once()

    async def test_worker_availability_can_change_after_registration(self):
        close = Mock()
        app = create_app(lambda: ServingResources(TEST_MODEL, False, close))
        async with app.router.lifespan_context(app), client_for(app) as client:
            await wait_for_phase(app, ServingPhase.UNAVAILABLE)
            await self.assert_unready(client)
            app.state.serving.set_worker_available(True)
            first = (await fetch(client, "/v1/models")).json()
            self.assertEqual(first["data"][0]["id"], TEST_MODEL.alias)
            app.state.serving.set_worker_available(False)
            await self.assert_unready(client)
            self.assertEqual((await fetch(client, "/health/live")).status_code, 200)
            app.state.serving.set_worker_available(True)
            self.assertEqual((await fetch(client, "/v1/models")).json(), first)
        close.assert_called_once()

    async def test_initialization_failure_is_sanitized_and_stays_live(self):
        secret = "/private/checkpoint?token=raw-secret"

        def initialize():
            raise RuntimeError(secret)

        app = create_app(initialize)
        with self.assertLogs("inference_lab.api", level="ERROR") as logs:
            async with app.router.lifespan_context(app), client_for(app) as client:
                await wait_for_phase(app, ServingPhase.UNAVAILABLE)
                await self.assert_unready(client)
                live = await fetch(client, "/health/live")
                self.assertEqual(live.status_code, 200)
        self.assertNotIn(secret, "\n".join(logs.output))

    async def test_configured_server_probes_respond_during_startup_and_saturation(self):
        loading = Event()
        finish_load = Event()
        work_started = Event()
        finish_work = Event()
        self.addCleanup(finish_load.set)
        self.addCleanup(finish_work.set)

        class GatedBackend(FakeBackend):
            def generate(self, prompt, max_tokens, cancelled):
                work_started.set()
                if not finish_work.wait(WAIT_LIMIT * 2):
                    raise RuntimeError("The test did not release fake inference.")
                yield from super().generate(prompt, max_tokens, cancelled)

        backend = GatedBackend()

        def load_backend(config):
            self.assertEqual(config.alias, "smollm2-135m")
            loading.set()
            if not finish_load.wait(WAIT_LIMIT * 2):
                raise RuntimeError("The test did not release model startup.")
            return backend

        app = configured_app(load_backend)
        async with app.router.lifespan_context(app), client_for(app) as client:
            try:
                self.assertTrue(await asyncio.to_thread(loading.wait, WAIT_LIMIT))
                self.assertEqual((await fetch(client, "/health/live")).status_code, 200)
                await self.assert_unready(client)
                metrics = await fetch(client, "/metrics")
                self.assertEqual(metrics.status_code, 200)
                self.assertIn("inference_lab_queue_depth 0\n", metrics.text)
            finally:
                finish_load.set()

            await wait_for_phase(app, ServingPhase.READY)
            scheduler = app.state.serving.snapshot.scheduler
            self.assertIsNotNone(scheduler)
            active = submit(scheduler, "active")
            try:
                self.assertTrue(await asyncio.to_thread(work_started.wait, WAIT_LIMIT))
                waiting = submit(scheduler, "waiting")
                metrics = await fetch(client, "/metrics")
                self.assertIn("inference_lab_queue_depth 1\n", metrics.text)
                self.assertIn("inference_lab_queue_wait_seconds_count 1\n", metrics.text)
                overload = await asyncio.wait_for(client.post("/v1/completions", json={
                    "model": backend.model_info.alias, "prompt": "overload", "max_tokens": 2,
                }), WAIT_LIMIT)
                self.assertEqual(overload.status_code, 429)
                metrics = await fetch(client, "/metrics")
                self.assertIn('inference_lab_requests_total{outcome="overloaded"} 1\n', metrics.text)
                self.assertEqual((await fetch(client, "/health/live")).status_code, 200)
                self.assertEqual((await fetch(client, "/health/ready")).status_code, 200)
                discovery = await fetch(client, "/v1/models")
                self.assertEqual(discovery.status_code, 200)
                self.assertEqual(discovery.json()["data"][0]["id"], backend.model_info.alias)
            finally:
                finish_work.set()

            await asyncio.wait_for(collect(active), WAIT_LIMIT)
            await asyncio.wait_for(collect(waiting), WAIT_LIMIT)
            metrics = await fetch(client, "/metrics")
            self.assertIn("inference_lab_queue_depth 0\n", metrics.text)
            self.assertIn("inference_lab_queue_wait_seconds_count 2\n", metrics.text)
            self.assertIn("inference_lab_generated_tokens_total 4\n", metrics.text)
        self.assertTrue(backend.closed)

    async def test_configured_server_becomes_unready_when_worker_loses_backend(self):
        class UnavailableBackend(FakeBackend):
            def prepare(self, prompt):
                raise GenerationError(Failure.NOT_READY)

        backend = UnavailableBackend()
        app = configured_app(lambda config: backend)
        async with app.router.lifespan_context(app), client_for(app) as client:
            await wait_for_phase(app, ServingPhase.READY)
            scheduler = app.state.serving.snapshot.scheduler
            with self.assertRaises(GenerationError) as error:
                await asyncio.wait_for(collect(submit(scheduler, "test")), WAIT_LIMIT)
            self.assertIs(error.exception.failure, Failure.NOT_READY)
            await self.assert_unready(client)
            self.assertIsNone(app.state.serving.snapshot.scheduler)
            self.assertEqual((await fetch(client, "/health/live")).status_code, 200)
        self.assertTrue(backend.closed)

    async def test_shutdown_closes_a_late_model_without_publishing_ready(self):
        started = Event()
        release = Event()
        close = Mock()

        def initialize():
            started.set()
            if not release.wait(WAIT_LIMIT * 2):
                raise RuntimeError("the test did not release the model load")
            return ServingResources(TEST_MODEL, True, close)

        app = create_app(initialize)
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        shutdown = None
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, WAIT_LIMIT))
            shutdown = asyncio.create_task(lifespan.__aexit__(None, None, None))
            await wait_for_phase(app, ServingPhase.STOPPING)
            close.assert_not_called()
            self.assertFalse(shutdown.done())
            async with client_for(app) as client:
                await self.assert_unready(client)
        finally:
            release.set()
            if shutdown is None:
                await lifespan.__aexit__(None, None, None)
            else:
                await asyncio.wait_for(shutdown, WAIT_LIMIT)
        close.assert_called_once()
        self.assertIs(app.state.serving.snapshot.phase, ServingPhase.STOPPING)
        self.assertIsNone(app.state.serving.snapshot.ready_model)

    async def test_startup_cleanup_survives_shutdown_task_cancellation(self):
        started = Event()
        release = Event()
        close = Mock()

        def initialize():
            started.set()
            if not release.wait(WAIT_LIMIT * 2):
                raise RuntimeError("the test did not release the model load")
            return ServingResources(TEST_MODEL, True, close)

        app = create_app(initialize)
        lifespan = app.router.lifespan_context(app)
        await lifespan.__aenter__()
        shutdown = None
        try:
            self.assertTrue(await asyncio.to_thread(started.wait, WAIT_LIMIT))
            shutdown = asyncio.create_task(lifespan.__aexit__(None, None, None))
            await wait_for_phase(app, ServingPhase.STOPPING)
            for _ in range(2):
                shutdown.cancel()
                await asyncio.sleep(0)
                self.assertFalse(shutdown.done())
        finally:
            release.set()
            if shutdown is None:
                await lifespan.__aexit__(None, None, None)
            else:
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(shutdown, WAIT_LIMIT)
        close.assert_called_once()
        self.assertIs(app.state.serving.snapshot.phase, ServingPhase.STOPPING)

    async def test_default_app_is_unready_without_real_worker(self):
        app = create_app()
        async with app.router.lifespan_context(app), client_for(app) as client:
            await self.assert_unready(client)
            self.assertEqual((await fetch(client, "/health/live")).status_code, 200)

    async def test_app_instances_keep_their_registrations_separate(self):
        other_model = ModelInfo("another-model", None, "cpu", "float32", 256)
        first = create_app(lambda: ServingResources(TEST_MODEL, True, Mock()))
        second = create_app(lambda: ServingResources(other_model, True, Mock()))
        async with (
            first.router.lifespan_context(first), client_for(first) as first_client,
            second.router.lifespan_context(second), client_for(second) as second_client,
        ):
            await wait_for_phase(first, ServingPhase.READY)
            await wait_for_phase(second, ServingPhase.READY)
            first_response = await fetch(first_client, "/v1/models")
            second_response = await fetch(second_client, "/v1/models")
            self.assertEqual(first_response.json()["data"][0]["id"], TEST_MODEL.alias)
            self.assertEqual(second_response.json()["data"][0]["id"], other_model.alias)


if __name__ == "__main__":
    unittest.main()
