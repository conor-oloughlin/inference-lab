import asyncio
import importlib.util
import json
import socket
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Event
from time import monotonic
from unittest.mock import patch

from fake_backend import FakeBackend
from inference_lab.contracts import GenerationRequest, TextDelta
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
    def initialize():
        scheduler = InferenceScheduler(backend, limits or SchedulerLimits())
        return ServingResources(scheduler.model_info, scheduler.available, scheduler.close, scheduler)

    return create_app(initialize)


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


class GatedBackend(FakeBackend):
    def __init__(self):
        super().__init__()
        self.started = Event()
        self.release = Event()
        self.cancelled = None

    def generate(self, prompt, max_tokens, cancelled):
        if not self.started.is_set():
            self.cancelled = cancelled
            self.started.set()
            if not self.release.wait(WAIT_LIMIT * 2):
                raise RuntimeError("The test did not release fake inference.")
        yield from super().generate(prompt, max_tokens, cancelled)


class CompletionTests(unittest.IsolatedAsyncioTestCase):
    def assert_error(self, response, status, code, error_type, param=None):
        self.assertEqual(response.status_code, status)
        body = response.json()
        self.assertEqual(set(body), {"error"})
        error = body["error"]
        self.assertEqual(set(error), {"code", "type", "param", "message"})
        self.assertEqual((error["code"], error["type"], error["param"]), (code, error_type, param))
        self.assertTrue(error["message"])

    async def test_json_completion_matches_fixture(self):
        expected = json.loads((FIXTURES / "completion-response.json").read_text())
        app = completion_app(FakeBackend())
        async with app_client(app) as client:
            model = (await client.get("/v1/models")).json()["data"][0]["id"]
            scheduler = app.state.serving.snapshot.scheduler
            with (
                patch("inference_lab.api.completions.time", return_value=expected["created"] + 0.5),
                patch.object(scheduler, "submit", wraps=scheduler.submit) as submit,
            ):
                before = monotonic()
                response = await client.post(PATH, json=VALID_REQUEST)
                after = monotonic()
            second = await client.post(PATH, json={**VALID_REQUEST, "stream": False, "max_tokens": 1})

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "application/json")
        body = response.json()
        completion_id = body["id"]
        self.assertRegex(completion_id, r"^cmpl_[0-9a-f]{32}$")
        self.assertEqual(body["model"], model)
        self.assertEqual({**body, "id": expected["id"]}, expected)
        scheduled = submit.call_args.args[0]
        self.assertEqual(
            (scheduled.request_id, scheduled.prompt, scheduled.max_tokens),
            (completion_id, VALID_REQUEST["prompt"], VALID_REQUEST["max_tokens"]),
        )
        self.assertLessEqual(before + 120, scheduled.deadline)
        self.assertLessEqual(scheduled.deadline, after + 120)

        self.assertEqual(second.status_code, 200)
        self.assertNotEqual(second.json()["id"], completion_id)
        self.assertEqual(second.json()["choices"], [
            {"text": "Hello", "index": 0, "finish_reason": "length", "logprobs": None},
        ])
        self.assertEqual(second.json()["usage"], {
            "prompt_tokens": 6, "completion_tokens": 1, "total_tokens": 7,
        })

    async def test_invalid_requests_are_rejected_before_admission(self):
        app = completion_app(FakeBackend())
        async with app_client(app) as client:
            scheduler = app.state.serving.snapshot.scheduler
            with patch.object(scheduler, "submit") as submit:
                for body in (b'{"prompt":"private-prompt"', b"[]", b"null", b'{"prompt":"\xff"}'):
                    with self.subTest(body=body):
                        response = await client.post(PATH, content=body)
                        self.assert_error(response, 400, "invalid_request", "invalid_request_error")
                        self.assertNotIn("private-prompt", response.text)

                for param, values in (
                    ("model", ("", 1, None)),
                    ("prompt", ("", ["Say hi"], 1, None)),
                    ("max_tokens", (True, 0, -1, 1.0, "1", None)),
                    ("stream", (True, 0, "false", None)),
                    ("stream_options", ({"include_usage": False}, None)),
                ):
                    for value in values:
                        with self.subTest(param=param, value=value):
                            response = await client.post(PATH, json={**VALID_REQUEST, param: value})
                            self.assert_error(
                                response, 400, "invalid_request", "invalid_request_error", param
                            )

                for param in ("model", "prompt", "max_tokens"):
                    response = await client.post(PATH, json={
                        key: value for key, value in VALID_REQUEST.items() if key != param
                    })
                    self.assert_error(response, 400, "invalid_request", "invalid_request_error", param)

                response = await client.post(PATH, json={**VALID_REQUEST, "private-unknown-key": 1})
                self.assert_error(response, 400, "invalid_request", "invalid_request_error")
                self.assertNotIn("private-unknown-key", response.text)

            submit.assert_not_called()

    async def test_unknown_model_alias_is_not_admitted_or_echoed(self):
        app = completion_app(FakeBackend())
        async with app_client(app) as client:
            with patch.object(app.state.serving.snapshot.scheduler, "submit") as submit:
                response = await client.post(PATH, json={**VALID_REQUEST, "model": "private-alias"})

        self.assert_error(response, 404, "model_not_found", "invalid_request_error", "model")
        self.assertNotIn("private-alias", response.text)
        submit.assert_not_called()

    async def test_model_must_have_an_available_scheduler(self):
        probe_only = create_app()
        registered = create_app(lambda: ServingResources(FakeBackend.model_info, True, lambda: None))
        for app, wait_for_registration in ((probe_only, False), (registered, True)):
            async with app_client(app, ready=wait_for_registration) as client:
                response = await client.post(PATH, json=VALID_REQUEST)
            self.assert_error(response, 503, "model_not_ready", "server_error")

    async def test_scheduler_rejects_output_prompt_and_context_limits(self):
        backend = FakeBackend()
        app = completion_app(backend, SchedulerLimits(max_prompt_tokens=30, max_output_tokens=8))
        async with app_client(app) as client:
            for prompt, max_tokens in (("hi", 9), ("a" * 31, 1), ("a" * 30, 3)):
                with self.subTest(prompt=prompt, max_tokens=max_tokens):
                    response = await client.post(PATH, json={
                        **VALID_REQUEST, "prompt": prompt, "max_tokens": max_tokens,
                    })
                    self.assert_error(response, 400, "token_limit_exceeded", "invalid_request_error")

    async def test_expired_deadline_maps_to_timeout(self):
        async with app_client(completion_app(FakeBackend())) as client:
            with patch("inference_lab.api.completions.monotonic", return_value=monotonic() - 121):
                response = await client.post(PATH, json=VALID_REQUEST)
        self.assert_error(response, 504, "request_timeout", "server_error")

    async def test_failure_after_partial_output_is_sanitized(self):
        class FailingBackend(FakeBackend):
            def generate(self, prompt, max_tokens, cancelled):
                yield TextDelta("private-output", 1)
                raise ValueError("private-exception /private/checkpoint")

        async with app_client(completion_app(FailingBackend())) as client:
            with self.assertLogs(level="INFO") as logs:
                response = await client.post(PATH, json={**VALID_REQUEST, "prompt": "private-prompt"})

        self.assert_error(response, 500, "inference_failed", "server_error")
        for secret in ("private-prompt", "private-output", "private-exception", "/private/checkpoint"):
            self.assertNotIn(secret, response.text)
            self.assertNotIn(secret, "\n".join(logs.output))

    async def test_full_queue_returns_overload_then_accepts_new_work(self):
        backend = GatedBackend()
        app = completion_app(backend, SchedulerLimits(queue_capacity=1))
        async with app_client(app) as client, asyncio.timeout(WAIT_LIMIT):
            active = asyncio.create_task(client.post(PATH, json=VALID_REQUEST))
            try:
                self.assertTrue(await asyncio.to_thread(backend.started.wait, WAIT_LIMIT))
                scheduler = app.state.serving.snapshot.scheduler
                waiting = scheduler.submit(GenerationRequest("waiting", "queued", 2, monotonic() + 10))
                response = await client.post(PATH, json=VALID_REQUEST)
                self.assertEqual(response.status_code, 429)
                expected = json.loads((FIXTURES / "queue-full-response.json").read_text())
                self.assertEqual(response.json(), expected)
                self.assertFalse(active.done())
                self.assertEqual((await client.get("/health/ready")).status_code, 200)
            finally:
                backend.release.set()
                self.assertEqual((await active).status_code, 200)
            self.assertEqual([event async for event in waiting][-1].usage.prompt_tokens, 6)
            self.assertEqual((await client.post(PATH, json=VALID_REQUEST)).status_code, 200)

    async def test_worker_shutdown_cancellation_maps_to_unavailable(self):
        backend = GatedBackend()
        app = completion_app(backend)
        async with app_client(app) as client, asyncio.timeout(WAIT_LIMIT):
            active = asyncio.create_task(client.post(PATH, json=VALID_REQUEST))
            try:
                self.assertTrue(await asyncio.to_thread(backend.started.wait, WAIT_LIMIT))
                app.state.serving.begin_shutdown()
                response = await active
                self.assert_error(response, 503, "model_not_ready", "server_error")
            finally:
                backend.release.set()

    async def test_cancelled_http_task_signals_the_active_handle(self):
        backend = GatedBackend()
        async with app_client(completion_app(backend)) as client, asyncio.timeout(WAIT_LIMIT):
            active = asyncio.create_task(client.post(PATH, json=VALID_REQUEST))
            try:
                self.assertTrue(await asyncio.to_thread(backend.started.wait, WAIT_LIMIT))
                active.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await active
                self.assertTrue(backend.cancelled.is_set())
            finally:
                backend.release.set()

    @unittest.skipUnless(importlib.util.find_spec("openai"), "Install the api-test extra for the SDK test.")
    async def test_sdk_completion_over_loopback(self):
        from openai import AsyncOpenAI

        backend = FakeBackend()
        server = uvicorn.Server(uvicorn.Config(
            completion_app(backend), log_config=None, timeout_graceful_shutdown=WAIT_LIMIT,
        ))
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            base_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
            serving = asyncio.create_task(server.serve(sockets=[listener]))
            try:
                async with asyncio.timeout(WAIT_LIMIT):
                    while not server.started:
                        if serving.done():
                            await serving
                            self.fail("Uvicorn stopped before it started accepting connections.")
                        await asyncio.sleep(0.01)
                    async with httpx.AsyncClient(base_url=base_url, trust_env=False) as http:
                        await wait_until_ready(http)
                        async with AsyncOpenAI(
                            base_url=f"{base_url}/v1", api_key="test-key", max_retries=0, http_client=http,
                        ) as client:
                            completion = await client.completions.create(**VALID_REQUEST, stream=False)
            finally:
                server.should_exit = True
                await asyncio.wait_for(serving, WAIT_LIMIT)

        self.assertEqual(completion.object, "text_completion")
        self.assertEqual(completion.model, VALID_REQUEST["model"])
        self.assertEqual(completion.choices[0].text, "Hello world")
        self.assertEqual(completion.choices[0].finish_reason, "stop")
        self.assertEqual(
            (completion.usage.prompt_tokens, completion.usage.completion_tokens, completion.usage.total_tokens),
            (6, 2, 8),
        )
        self.assertTrue(backend.closed)
