import asyncio
import importlib.util
import unittest
from contextlib import asynccontextmanager
from threading import Event
from unittest.mock import Mock, patch

from inference_lab.contracts import ModelInfo

if not all(importlib.util.find_spec(name) for name in ("fastapi", "httpx")):
    raise unittest.SkipTest("Install the api and api-test extras to run HTTP probe tests.")

import httpx
from fastapi import FastAPI

from inference_lab.api import ServingPhase, ServingResources, create_app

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


class ProbeTests(unittest.IsolatedAsyncioTestCase):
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

    async def test_probes_finish_during_active_generation_with_full_queue(self):
        # A held worker with one waiting item represents a full one-item queue.
        # Status depends on whether that worker is healthy, not room in the queue.
        work_started = Event()
        finish_work = Event()
        waiting = asyncio.Queue(maxsize=1)
        close = Mock()

        def run_fake_generation():
            work_started.set()
            return finish_work.wait(WAIT_LIMIT * 2)

        app = create_app(lambda: ServingResources(TEST_MODEL, True, close))
        async with app.router.lifespan_context(app), client_for(app) as client:
            await wait_for_phase(app, ServingPhase.READY)
            generation = asyncio.create_task(asyncio.to_thread(run_fake_generation))
            try:
                self.assertTrue(await asyncio.to_thread(work_started.wait, WAIT_LIMIT))
                waiting.put_nowait("next request")
                self.assertTrue(waiting.full())
                self.assertEqual((await fetch(client, "/health/live")).status_code, 200)
                self.assertEqual((await fetch(client, "/health/ready")).status_code, 200)
                self.assertEqual((await fetch(client, "/v1/models")).status_code, 200)
                self.assertFalse(generation.done())
            finally:
                finish_work.set()
                self.assertTrue(await asyncio.wait_for(generation, WAIT_LIMIT))
        close.assert_called_once()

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
