import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from completion_fixtures import app_client
from inference_lab.api import create_app
from inference_lab.metrics import ServingMetrics


class LabAPITests(unittest.IsolatedAsyncioTestCase):
    async def test_headless_server_keeps_metrics_and_explains_how_to_build_the_lab(self):
        with TemporaryDirectory() as temporary:
            async with app_client(create_app(lab_dist=Path(temporary)), ready=False) as client:
                page = await client.get("/lab")
                self.assertEqual(page.status_code, 503)
                self.assertIn("npm --prefix frontend run build", page.text)
                self.assertEqual((await client.get("/health/live")).status_code, 200)
                response = await client.get("/api/lab/metrics")
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["generated_tokens_total"], 0)

    async def test_frontend_build_serves_on_the_same_origin(self):
        with TemporaryDirectory() as temporary:
            dist = Path(temporary)
            (dist / "assets").mkdir()
            (dist / "index.html").write_text('<script type="module" src="/lab/assets/app.js"></script>')
            (dist / "assets" / "app.js").write_text("export {};")

            async with app_client(create_app(lab_dist=dist), ready=False) as client:
                for path in ("/lab", "/lab/"):
                    page = await client.get(path)
                    self.assertEqual(page.status_code, 200)
                    self.assertEqual(page.headers["cache-control"], "no-store")
                    self.assertIn("/lab/assets/app.js", page.text)
                self.assertEqual((await client.get("/lab/assets/app.js")).text, "export {};")
                self.assertEqual((await client.get("/lab/assets/missing.js")).status_code, 404)

    async def test_lab_snapshot_and_prometheus_share_the_recorder(self):
        recorder = ServingMetrics()
        recorder.set_queue_depth(2)
        recorder.record_generated_tokens(9)
        recorder.record_request("success", 0.25)
        recorder.record_request("timeout", 0.75)

        async with app_client(create_app(metrics=recorder), ready=False) as client:
            response = await client.get("/api/lab/metrics")
            scrape = await client.get("/metrics")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["cache-control"], "no-store")
        snapshot = response.json()
        self.assertEqual(snapshot["schema_version"], 1)
        self.assertEqual(snapshot["instance_id"], recorder.snapshot().instance_id)
        self.assertLessEqual(snapshot["started_at"], snapshot["collected_at"])
        samples = dict(line.rsplit(" ", 1) for line in scrape.text.splitlines() if not line.startswith("#"))
        for outcome, count in snapshot["request_outcomes"].items():
            self.assertEqual(count, int(samples[f'inference_lab_requests_total{{outcome="{outcome}"}}']))
        self.assertEqual(snapshot["queue_depth"], int(samples["inference_lab_queue_depth"]))
        self.assertEqual(snapshot["generated_tokens_total"], int(samples["inference_lab_generated_tokens_total"]))
        self.assertEqual(snapshot["request_duration_seconds"], {
            "count": int(samples["inference_lab_request_duration_seconds_count"]),
            "sum_seconds": float(samples["inference_lab_request_duration_seconds_sum"]),
        })
