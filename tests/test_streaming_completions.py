import asyncio
import importlib.util
import json
import unittest
from threading import Event
from time import monotonic
from unittest.mock import patch

from completion_fixtures import (
    FIXTURES, PATH, VALID_REQUEST, WAIT_LIMIT, app_client, completion_app, loopback_client,
)
from fake_backend import FakeBackend
from inference_lab.api.completion_response import CompletionResponse
from inference_lab.contracts import GenerationFinished, GenerationRequest, TextDelta, Usage
from inference_lab.scheduler import SchedulerLimits

STREAM_REQUEST = json.loads((FIXTURES / "completion-stream-request.json").read_text())
SDK_INSTALLED = importlib.util.find_spec("openai") is not None


class PausingBackend(FakeBackend):
    """Pause the first request so the test controls when the worker can exit."""

    def __init__(self, *, after_first_chunk):
        super().__init__()
        self.after_first_chunk = after_first_chunk
        self.started = Event()
        self.release = Event()
        self.exited = Event()
        self.cancellation = None

    def generate(self, prompt, max_tokens, cancelled):
        events = super().generate(prompt, max_tokens, cancelled)
        if self.started.is_set():
            yield from events
            return

        self.cancellation = cancelled
        try:
            if self.after_first_chunk:
                yield next(events)
            self.started.set()
            if not self.release.wait(WAIT_LIMIT * 2):
                raise RuntimeError("The test did not release fake inference.")
            yield from events
        finally:
            self.exited.set()


class StreamingCompletionsTests(unittest.IsolatedAsyncioTestCase):
    def read_frames(self, body):
        self.assertTrue(body.endswith("\n\n"))
        frames = []
        for frame in body.removesuffix("\n\n").split("\n\n"):
            self.assertTrue(frame.startswith("data: "))
            self.assertNotIn("\n", frame)
            data = frame.removeprefix("data: ")
            frames.append(data if data == "[DONE]" else json.loads(data))
        return frames

    def assert_stream_matches_fixture(self, response, fixture):
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "text/event-stream")
        actual = self.read_frames(response.text)
        expected = self.read_frames((FIXTURES / fixture).read_text())
        completion_id, created = actual[0]["id"], actual[0]["created"]
        self.assertRegex(completion_id, r"^cmpl_[0-9a-f]{32}$")
        self.assertIsInstance(created, int)
        for frame in expected:
            if isinstance(frame, dict) and "id" in frame:
                frame.update(id=completion_id, created=created)
        self.assertEqual(actual, expected)

    async def read_frame(self, lines):
        line = await anext(lines)
        self.assertTrue(line.startswith("data: "))
        self.assertEqual(await anext(lines), "")
        data = line.removeprefix("data: ")
        return data if data == "[DONE]" else json.loads(data)

    async def assert_worker_recovers(self, backend, client):
        self.assertTrue(await asyncio.to_thread(backend.cancellation.wait, WAIT_LIMIT))
        self.assertFalse(backend.exited.is_set())
        backend.release.set()
        followup = await client.post(PATH, json=VALID_REQUEST)
        self.assertEqual(followup.status_code, 200)
        self.assertEqual(followup.json()["choices"][0]["text"], "Hello world")
        self.assertTrue(backend.exited.is_set())

    async def test_stream_with_usage_matches_fixture(self):
        async with app_client(completion_app(FakeBackend())) as client:
            response = await client.post(PATH, json=STREAM_REQUEST)
        self.assert_stream_matches_fixture(response, "completion-stream.sse")

    async def test_stream_without_usage_omits_the_field_and_extra_chunk(self):
        async with app_client(completion_app(FakeBackend())) as client:
            for options in ({}, {"stream_options": {}}, {"stream_options": {"include_usage": False}}):
                with self.subTest(options=options):
                    response = await client.post(PATH, json={**VALID_REQUEST, "stream": True, **options})
                    self.assertEqual(response.status_code, 200)
                    first, second, finish, done = self.read_frames(response.text)
                    self.assertEqual([first["choices"][0]["text"], second["choices"][0]["text"]], ["Hello", " world"])
                    self.assertEqual(finish["choices"][0]["finish_reason"], "stop")
                    self.assertEqual(done, "[DONE]")
                    for frame in (first, second, finish):
                        self.assertNotIn("usage", frame)

    async def test_invalid_stream_options_are_rejected_before_admission(self):
        app = completion_app(FakeBackend())
        async with app_client(app) as client:
            with patch.object(app.state.serving.snapshot.scheduler, "submit") as submit:
                for options in (None, [], True, {"private-key": True}, {"include_usage": None},
                                {"include_usage": 1}, {"include_usage": "false"}):
                    with self.subTest(options=options):
                        response = await client.post(PATH, json={**STREAM_REQUEST, "stream_options": options})
                        self.assertEqual(response.status_code, 400)
                        self.assertEqual(response.json()["error"]["param"], "stream_options")
                        self.assertNotIn("private-key", response.text)
                submit.assert_not_called()

    async def test_empty_deltas_are_skipped_and_content_is_utf8(self):
        class UnicodeBackend(FakeBackend):
            def generate(self, prompt, max_tokens, cancelled):
                yield TextDelta("", 1)
                yield TextDelta("café\n雪", 2)
                yield GenerationFinished("stop", Usage(prompt.prompt_tokens, 2))

        async with app_client(completion_app(UnicodeBackend())) as client:
            response = await client.post(PATH, json=STREAM_REQUEST)
        first, finish, usage, done = self.read_frames(response.text)
        self.assertIn("café".encode(), response.content)
        self.assertEqual(first["choices"][0]["text"], "café\n雪")
        self.assertEqual(finish["choices"][0]["text"], "")
        self.assertEqual(usage["usage"]["completion_tokens"], 2)
        self.assertEqual(done, "[DONE]")

    async def test_finish_can_be_the_first_event(self):
        class FinishOnlyBackend(FakeBackend):
            def generate(self, prompt, max_tokens, cancelled):
                yield GenerationFinished("stop", Usage(prompt.prompt_tokens, 0))

        async with app_client(completion_app(FinishOnlyBackend())) as client:
            response = await client.post(PATH, json=STREAM_REQUEST)
        self.assertEqual(response.status_code, 200)
        finish, usage, done = self.read_frames(response.text)
        self.assertEqual(finish["choices"][0], {"text": "", "index": 0, "logprobs": None, "finish_reason": "stop"})
        self.assertEqual(usage["usage"], {"prompt_tokens": 6, "completion_tokens": 0, "total_tokens": 6})
        self.assertEqual(done, "[DONE]")

    async def test_early_scheduler_failures_use_json_status(self):
        cases = (
            (FakeBackend(), SchedulerLimits(max_output_tokens=1), 400, "token_limit_exceeded"),
            (FakeBackend(fail_after_tokens=0), None, 500, "inference_failed"),
        )
        for backend, limits, status, code in cases:
            with self.subTest(code=code):
                async with app_client(completion_app(backend, limits)) as client:
                    response = await client.post(PATH, json=STREAM_REQUEST)
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.headers["content-type"], "application/json")
                self.assertEqual(response.json()["error"]["code"], code)

    async def test_failure_after_only_empty_deltas_still_uses_json_status(self):
        class EmptyThenFailBackend(FakeBackend):
            def generate(self, prompt, max_tokens, cancelled):
                yield TextDelta("", 1)
                raise ValueError("private backend details")

        async with app_client(completion_app(EmptyThenFailBackend())) as client:
            response = await client.post(PATH, json=STREAM_REQUEST)
        self.assertEqual(response.status_code, 500)
        self.assertEqual(response.json()["error"]["code"], "inference_failed")
        self.assertNotIn("private backend details", response.text)

    async def test_midstream_failure_matches_sanitized_error_fixture(self):
        class FailingBackend(FakeBackend):
            def generate(self, prompt, max_tokens, cancelled):
                yield TextDelta("Hello", 1)
                raise ValueError("private backend details /local/checkpoint")

        app = completion_app(FailingBackend())
        async with app_client(app) as client:
            response = await client.post(PATH, json={**VALID_REQUEST, "stream": True, "prompt": "private prompt"})
        self.assert_stream_matches_fixture(response, "completion-failure.sse")
        metrics = app.state.metrics.snapshot()
        self.assertEqual(metrics.request_outcomes["backend_error"], 1)
        self.assertEqual(metrics.request_duration_seconds.count, 1)
        self.assertEqual(metrics.generated_tokens_total, 1)

    async def test_disconnect_before_headers_cancels_json_and_streaming(self):
        for stream in (True, False):
            with self.subTest(stream=stream):
                backend = PausingBackend(after_first_chunk=False)
                app = completion_app(backend)
                headers_sent = Event()

                async def observe_headers(scope, receive, send):
                    async def observe(message):
                        if message["type"] == "http.response.start" and scope["path"] == PATH:
                            headers_sent.set()
                        await send(message)

                    await app(scope, receive, observe)

                async with loopback_client(observe_headers) as client:
                    try:
                        _, writer = await asyncio.open_connection(client.base_url.host, client.base_url.port)
                        try:
                            body = json.dumps({**VALID_REQUEST, "stream": stream}).encode()
                            writer.write(
                                f"POST {PATH} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                                f"Content-Length: {len(body)}\r\n\r\n".encode() + body
                            )
                            await writer.drain()
                            self.assertTrue(await asyncio.to_thread(backend.started.wait, WAIT_LIMIT))
                        finally:
                            writer.close()
                            await writer.wait_closed()
                        self.assertTrue(await asyncio.to_thread(backend.cancellation.wait, WAIT_LIMIT))
                        self.assertFalse(headers_sent.is_set())
                        await self.assert_worker_recovers(backend, client)
                    finally:
                        backend.release.set()
                metrics = app.state.metrics.snapshot()
                self.assertEqual(metrics.request_outcomes["cancelled"], 1)
                self.assertEqual(metrics.request_outcomes["success"], 1)
                self.assertEqual(metrics.request_duration_seconds.count, 2)
                self.assertEqual(metrics.generated_tokens_total, 2)

    async def test_disconnect_after_first_chunk_cancels_and_releases_worker(self):
        backend = PausingBackend(after_first_chunk=True)
        app = completion_app(backend)
        async with loopback_client(app) as client:
            try:
                async with client.stream("POST", PATH, json=STREAM_REQUEST) as response:
                    self.assertEqual(response.status_code, 200)
                    first = await self.read_frame(response.aiter_lines())
                    self.assertEqual(first["choices"][0]["text"], "Hello")
                    self.assertTrue(await asyncio.to_thread(backend.started.wait, WAIT_LIMIT))
                    self.assertFalse(backend.exited.is_set())
                await self.assert_worker_recovers(backend, client)
            finally:
                backend.release.set()
        metrics = app.state.metrics.snapshot()
        self.assertEqual(metrics.request_outcomes["cancelled"], 1)
        self.assertEqual(metrics.request_outcomes["success"], 1)
        self.assertEqual(metrics.request_duration_seconds.count, 2)
        self.assertEqual(metrics.generated_tokens_total, 3)

    async def test_closed_connection_during_write_cancels_the_handle(self):
        backend = PausingBackend(after_first_chunk=True)
        app = completion_app(backend)

        async def receive():
            await asyncio.Event().wait()

        async def send(message):
            if message["type"] == "http.response.body":
                raise BrokenPipeError()

        async with app_client(app) as client:
            try:
                scheduler = app.state.serving.snapshot.scheduler
                handle = scheduler.submit(GenerationRequest("write-failed", "Say hi", 8, monotonic() + WAIT_LIMIT))
                response = CompletionResponse(handle, "write-failed", 0, "local-model", stream=True, include_usage=False)
                await asyncio.wait_for(response({}, receive, send), WAIT_LIMIT)
                await self.assert_worker_recovers(backend, client)
            finally:
                backend.release.set()

    async def test_timeout_before_headers_returns_504_and_releases_worker(self):
        backend = PausingBackend(after_first_chunk=False)
        app = completion_app(backend)
        async with loopback_client(app) as client:
            try:
                with patch("inference_lab.api.completions.DEFAULT_REQUEST_TIMEOUT_SECONDS", 1):
                    response = await client.post(PATH, json=STREAM_REQUEST)
                self.assertTrue(backend.started.is_set())
                self.assertEqual(response.status_code, 504)
                self.assertEqual(response.headers["content-type"], "application/json")
                self.assertEqual(response.json()["error"]["code"], "request_timeout")
                await self.assert_worker_recovers(backend, client)
            finally:
                backend.release.set()
        metrics = app.state.metrics.snapshot()
        self.assertEqual(metrics.request_outcomes["timeout"], 1)
        self.assertEqual(metrics.request_outcomes["success"], 1)
        self.assertEqual(metrics.generated_tokens_total, 2)

    async def test_timeout_after_first_chunk_sends_terminal_error_and_releases_worker(self):
        backend = PausingBackend(after_first_chunk=True)
        app = completion_app(backend)
        async with loopback_client(app) as client:
            try:
                with patch("inference_lab.api.completions.DEFAULT_REQUEST_TIMEOUT_SECONDS", 1):
                    async with client.stream("POST", PATH, json=STREAM_REQUEST) as response:
                        self.assertEqual(response.status_code, 200)
                        lines = response.aiter_lines()
                        first = await self.read_frame(lines)
                        self.assertEqual(first["choices"][0]["text"], "Hello")
                        error = await self.read_frame(lines)
                        self.assertEqual(set(error), {"error"})
                        self.assertEqual(error["error"]["code"], "request_timeout")
                        self.assertEqual([line async for line in lines], [])
                await self.assert_worker_recovers(backend, client)
            finally:
                backend.release.set()
        metrics = app.state.metrics.snapshot()
        self.assertEqual(metrics.request_outcomes["timeout"], 1)
        self.assertEqual(metrics.request_outcomes["success"], 1)
        self.assertEqual(metrics.request_duration_seconds.count, 2)
        self.assertEqual(metrics.generated_tokens_total, 3)

    @unittest.skipUnless(SDK_INSTALLED, "Install the api-test extra for the SDK test.")
    async def test_sdk_stream_over_loopback(self):
        from openai import AsyncOpenAI

        async with loopback_client(completion_app(FakeBackend())) as http, AsyncOpenAI(
            base_url=http.base_url.join("/v1"), api_key="test-key", max_retries=0, http_client=http,
        ) as client:
            stream = await client.completions.create(**STREAM_REQUEST)
            async with stream:
                first, second, finish, usage = [chunk async for chunk in stream]

        self.assertEqual("".join(chunk.choices[0].text for chunk in (first, second)), "Hello world")
        self.assertEqual(finish.choices[0].finish_reason, "stop")
        self.assertEqual(usage.choices, [])
        self.assertEqual(
            (usage.usage.prompt_tokens, usage.usage.completion_tokens, usage.usage.total_tokens), (6, 2, 8),
        )

    @unittest.skipUnless(SDK_INSTALLED, "Install the api-test extra for the SDK test.")
    async def test_sdk_raises_for_midstream_failure(self):
        from openai import APIError, AsyncOpenAI

        async with loopback_client(completion_app(FakeBackend(fail_after_tokens=1))) as http, AsyncOpenAI(
            base_url=http.base_url.join("/v1"), api_key="test-key", max_retries=0, http_client=http,
        ) as client:
            stream = await client.completions.create(**STREAM_REQUEST)
            async with stream:
                first = await anext(stream)
                self.assertEqual(first.choices[0].text, "Hello")
                with self.assertRaises(APIError) as failure:
                    await anext(stream)
                self.assertEqual(failure.exception.body["code"], "inference_failed")
