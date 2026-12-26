import unittest

from completion_fixtures import PATH, VALID_REQUEST, app_client, completion_app
from fake_backend import FakeBackend
from inference_lab.api import create_app
from inference_lab.contracts import GenerationFinished, TextDelta, Usage


class MetricsAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_scrape_matches_snapshot_for_json_and_sse(self):
        class TokenBackend(FakeBackend):
            def generate(self, prompt, max_tokens, cancelled):
                yield TextDelta("", 1)
                yield TextDelta("private generated text", 2)
                yield TextDelta("!", 2)
                yield GenerationFinished("stop", Usage(prompt.prompt_tokens, 3))

        app = completion_app(TokenBackend())
        request = {**VALID_REQUEST, "prompt": "private prompt"}
        async with app_client(app) as client:
            completion = await client.post(PATH, json=request)
            self.assertEqual(completion.status_code, 200)
            self.assertEqual((await client.post(PATH, json={**request, "stream": True})).status_code, 200)
            self.assertEqual((await client.post(PATH, json={**request, "max_tokens": 0})).status_code, 400)
            self.assertEqual((await client.post(PATH, json={**request, "model": "private model"})).status_code, 404)
            scrape = await client.get("/metrics")

        self.assertEqual(scrape.status_code, 200)
        self.assertEqual(scrape.headers["content-type"], "text/plain; version=0.0.4; charset=utf-8")
        self.assertTrue(scrape.text.endswith("\n"))
        self.assertNotIn(request["prompt"], scrape.text)
        self.assertNotIn("private generated text", scrape.text)
        self.assertNotIn("private model", scrape.text)
        self.assertNotIn(completion.json()["id"], scrape.text)

        metrics = app.state.metrics.snapshot()
        self.assertEqual(dict(metrics.request_outcomes), {
            "success": 2, "invalid": 1, "model_not_found": 1, "not_ready": 0,
            "overloaded": 0, "timeout": 0, "cancelled": 0, "backend_error": 0,
        })
        samples = dict(line.rsplit(" ", 1) for line in scrape.text.splitlines() if not line.startswith("#"))
        expected = {f'inference_lab_requests_total{{outcome="{key}"}}': str(count)
                    for key, count in metrics.request_outcomes.items()}
        self.assertEqual(metrics.generated_tokens_total, 6)
        expected.update(inference_lab_queue_depth="0", inference_lab_generated_tokens_total="6")
        for name, histogram, count in (
            ("inference_lab_request_duration_seconds", metrics.request_duration_seconds, 4),
            ("inference_lab_queue_wait_seconds", metrics.queue_wait_seconds, 2),
            ("inference_lab_first_token_seconds", metrics.first_token_seconds, 2),
            ("inference_lab_inter_token_seconds", metrics.inter_token_seconds, 4),
        ):
            self.assertEqual(histogram.count, count)
            expected[f"{name}_count"] = str(count)
            expected[f"{name}_sum"] = str(histogram.sum_seconds)
            for bucket in histogram.buckets:
                bound = "+Inf" if bucket.upper_bound_seconds is None else str(bucket.upper_bound_seconds)
                expected[f'{name}_bucket{{le="{bound}"}}'] = str(bucket.cumulative_count)
        expected.update({
            "inference_lab_" + name: str(value) for name, value in {
                "active_sequences": 0, "max_batch_size": 1, "kv_used_tokens": 0,
                "kv_capacity_tokens": 0, "kv_allocated_bytes": 0, "steps_total": 6,
                "batch_rows_total": 6, "prefill_tokens_total": 28, "decode_tokens_total": 4,
            }.items()
        })
        self.assertEqual(samples, expected)

    async def test_probe_only_apps_expose_independent_metrics(self):
        first, second = create_app(), create_app()
        async with app_client(first, ready=False) as client:
            self.assertEqual((await client.post(PATH, json=VALID_REQUEST)).status_code, 503)
            self.assertEqual((await client.get(PATH)).status_code, 405)
            scrape = await client.get("/metrics")
        self.assertIn('inference_lab_requests_total{outcome="not_ready"} 1\n', scrape.text)
        self.assertEqual(first.state.metrics.snapshot().request_duration_seconds.count, 1)
        self.assertEqual(second.state.metrics.snapshot().request_duration_seconds.count, 0)
        self.assertNotEqual(first.state.metrics.snapshot().instance_id, second.state.metrics.snapshot().instance_id)
