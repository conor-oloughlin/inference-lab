import asyncio
import json
import unittest
from unittest.mock import patch

from completion_fixtures import PATH, VALID_REQUEST, app_client
from inference_lab.api import ServingPhase, create_app
from inference_lab.config import ConfigError
from inference_lab.runtime import ModelLoadError
from step_fixtures import FakeSteps
from test_api import configured_app, wait_for_phase


class BatchAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_real_server_wiring_mixes_json_and_streaming(self):
        backend = FakeSteps()
        with patch("inference_lab.runtime.load_step_backend", return_value=backend) as load:
            app = configured_app(None, "--scheduler", "fixed", "--max-batch-size", "2",
                                 "--batch-window-ms", "1000", "--max-request-bytes", "4096")
            async with app_client(app) as client:
                a, b = await asyncio.gather(
                    client.post(PATH, json={**VALID_REQUEST, "prompt": "a", "max_tokens": 3}),
                    client.post(PATH, json={**VALID_REQUEST, "prompt": "beta", "max_tokens": 2,
                                            "stream": True, "stream_options": {"include_usage": True}}),
                )
                self.assertEqual(a.json()["choices"][0]["text"], "aaa")
                frames = b.text.split("\n\n")
                self.assertEqual(frames[-2], "data: [DONE]")
                chunks = [json.loads(frame[6:]) for frame in frames[:-2]]
                self.assertEqual([chunk["choices"][0]["text"] for chunk in chunks[:-1]], ["b", "b", ""])
                self.assertEqual(chunks[-1]["usage"]["total_tokens"], 6)
                snapshot = (await client.get("/api/lab/metrics")).json()
                self.assertEqual(snapshot["engine"]["scheduler"], "fixed")
                self.assertEqual(snapshot["engine"]["prefill_tokens"], 5)
                self.assertEqual(snapshot["first_token_seconds"]["count"], 2)
                self.assertEqual(snapshot["inter_token_seconds"]["count"], 3)
                self.assertEqual(snapshot["request_outcomes"]["success"], 2)
        self.assertEqual(load.call_args.args[1], 2)
        self.assertTrue(backend.closed)

    async def test_body_limit_accepts_boundary_and_stops_before_end_of_stream(self):
        content = json.dumps(VALID_REQUEST).encode()
        app = create_app(max_request_bytes=len(content))

        async def oversized():
            yield content
            yield b" "
            self.fail("Read past the byte limit.")

        async with app_client(app, ready=False) as client:
            self.assertEqual((await client.post(PATH, content=content)).status_code, 503)
            for data in (oversized(), content + b" "):
                response = await client.post(PATH, content=data)
                self.assertEqual(response.status_code, 413)
                self.assertEqual(response.json()["error"]["code"], "request_too_large")
        self.assertEqual(app.state.metrics.snapshot().request_outcomes["invalid"], 2)

    async def test_startup_guidance_is_sanitized(self):
        for kind, hint in [(ConfigError, "profile"), (ModelLoadError, "smoke"), (MemoryError, "batch-size")]:
            def fail():
                raise kind("/private/path/name token")
            app = create_app(fail)
            with self.assertLogs("inference_lab.api", "ERROR") as logs:
                async with app_client(app, ready=False):
                    await wait_for_phase(app, ServingPhase.UNAVAILABLE)
            self.assertIn(hint, logs.output[0])
            self.assertNotIn("/private/", logs.output[0])
