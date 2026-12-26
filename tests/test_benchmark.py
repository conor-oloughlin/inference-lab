import asyncio
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from dataclasses import asdict, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import patch

if importlib.util.find_spec("httpx") is None:
    raise unittest.SkipTest("Install the benchmark or api-test extra to run benchmark tests.")

import httpx

from inference_lab.benchmark.__main__ import main
from inference_lab.benchmark.client import Outcome, RequestResult, measure_request
from inference_lab.benchmark.inputs import (
    BenchmarkInputError, ServingMetadata, load_serving_metadata, load_workload,
)
from inference_lab.benchmark.report import build_report, write_report
from inference_lab.benchmark.runner import Phase, run_benchmark

ROOT = Path(__file__).resolve().parent.parent
WORKLOAD_PATH = ROOT / "benchmarks" / "workloads" / "short-prompts.json"
FIXTURES = ROOT / "tests" / "fixtures"
HTTP = FIXTURES / "http"
ENDPOINT = httpx.URL("http://local/v1/completions")
SUCCESS_STREAM = (HTTP / "completion-stream.sse").read_text()
SSE_HEADERS = {"Content-Type": "text/event-stream; charset=utf-8"}
START = datetime(2026, 1, 1, tzinfo=UTC)
CLIENT_VERSIONS = {"python": "3.13.0", "httpx": "0.28.0", "inference_lab": "0.1.0.dev0"}
FIXTURE_METADATA = ServingMetadata(
    checkpoint_id="example/fixture-model", revision="fixture-revision",
    hardware="fixture host", backend="fake", device="cpu", precision="float32",
    software_versions={"inference_lab": "0.1.0.dev0"},
)


class TimedStream(httpx.AsyncByteStream):
    def __init__(self, stream, clock):
        self.frames = stream.rstrip("\n").split("\n\n")
        self.clock = clock

    async def __aiter__(self):
        for frame in self.frames:
            self.clock[0] += 1
            yield f"{frame}\n\n".encode()


class BenchmarkClientTests(unittest.IsolatedAsyncioTestCase):
    async def measure(self, response, *, timeout=1):
        async def send(request):
            if isinstance(response, Exception):
                raise response
            return response

        async with httpx.AsyncClient(transport=httpx.MockTransport(send), timeout=None) as client:
            return await measure_request(client, ENDPOINT, "local-model", "Say hi", 8, timeout)

    async def test_stream_usage_and_timing_start_before_headers(self):
        # An empty content frame and an SSE comment cannot start first-content timing.
        empty_frame = SUCCESS_STREAM.split("\n\n", 1)[0].replace('"text":"Hello"', '"text":""')
        clock = [10]

        async def send(request):
            self.assertEqual(request.url, ENDPOINT)
            self.assertEqual(request.method, "POST")
            expected = json.loads((HTTP / "completion-stream-request.json").read_text())
            self.assertEqual(json.loads(request.content), expected)
            clock[0] += 3
            stream = f": keepalive\n\n{empty_frame}\n\n{SUCCESS_STREAM}"
            return httpx.Response(200, headers=SSE_HEADERS, stream=TimedStream(stream, clock))

        async with httpx.AsyncClient(transport=httpx.MockTransport(send), timeout=None) as client:
            result = await measure_request(
                client, ENDPOINT, "local-model", "Say hi", 8, 1, clock=lambda: clock[0],
            )
        self.assertEqual(result, RequestResult(Outcome.SUCCESS, 10, 6, 2))

    async def test_sse_separators_survive_split_utf8_and_crlf(self):
        class Bytes(httpx.AsyncByteStream):
            async def __aiter__(self):
                for byte in payload:
                    yield bytes([byte])

        for ending in ("\r", "\r\n", "\n"):
            text = SUCCESS_STREAM.replace("Hello", "a\u2028b\u0085c\u2029d").replace("\n", ending)
            payload = text.encode("utf-8-sig")
            response = httpx.Response(200, headers=SSE_HEADERS, stream=Bytes())
            self.assertEqual((await self.measure(response)).outcome, Outcome.SUCCESS)

    async def test_http_and_transport_outcomes(self):
        queue_full = json.loads((HTTP / "queue-full-response.json").read_text())
        cases = (
            (httpx.Response(429, json=queue_full), Outcome.REJECTED),
            (httpx.Response(504, json={"error": {"code": "request_timeout"}}), Outcome.TIMEOUT),
            (httpx.Response(500, json={"error": {"code": "inference_failed"}}), Outcome.FAILED),
            (httpx.Response(200, json={"choices": []}), Outcome.FAILED),
            (httpx.ConnectError("fixture connection failure"), Outcome.FAILED),
        )
        for response, expected in cases:
            with self.subTest(response=response):
                self.assertEqual(await self.measure(response), RequestResult(expected))

    async def test_stream_failures_and_truncation(self):
        failure_stream = (HTTP / "completion-failure.sse").read_text()
        cases = (
            (failure_stream, Outcome.FAILED),
            (failure_stream.replace("inference_failed", "request_timeout"), Outcome.TIMEOUT),
            (failure_stream.replace("inference_failed", "queue_full"), Outcome.REJECTED),
            (SUCCESS_STREAM.split("data: [DONE]", 1)[0], Outcome.FAILED),
            ("data: [DONE]\n\n", Outcome.FAILED),
            ("data: malformed\n\n", Outcome.FAILED),
        )
        for stream, expected in cases:
            with self.subTest(expected=expected, stream=stream):
                response = httpx.Response(200, headers=SSE_HEADERS, text=stream)
                self.assertEqual(await self.measure(response), RequestResult(expected))

    async def test_success_without_content_or_usable_usage(self):
        finish = SUCCESS_STREAM.split("\n\n")[2]
        usage = SUCCESS_STREAM.split("\n\n")[3]
        cases = (
            ("", None),
            (usage.replace('"completion_tokens":2', '"completion_tokens":true') + "\n\n", None),
            (usage.replace('"completion_tokens":2', '"completion_tokens":0') + "\n\n", 0),
        )
        for usage_frame, expected in cases:
            stream = f"{finish}\n\n{usage_frame}data: [DONE]\n\n"
            result = await self.measure(httpx.Response(200, headers=SSE_HEADERS, text=stream))
            self.assertIs(result.outcome, Outcome.SUCCESS)
            self.assertIsNotNone(result.latency_seconds)
            self.assertIsNone(result.first_content_seconds)
            self.assertEqual(result.completion_tokens, expected)

    async def test_deadline_closes_stalled_stream(self):
        waiting = asyncio.Event()
        closed = asyncio.Event()

        class StalledStream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield b"data: {\"choices\":[{\"text\":\"partial\",\"finish_reason\":null}]}\n\n"
                waiting.set()
                await asyncio.Future()

            async def aclose(self):
                closed.set()

        response = httpx.Response(200, headers=SSE_HEADERS, stream=StalledStream())
        result = await self.measure(response, timeout=0.2)
        self.assertTrue(waiting.is_set())
        self.assertTrue(closed.is_set())
        self.assertEqual(result, RequestResult(Outcome.TIMEOUT))

    async def test_runner_cycles_warmup_and_bounds_concurrency(self):
        workload = load_workload(WORKLOAD_PATH)
        count = len(workload.prompts)
        warmup_count = count + 2
        sent = []
        warmups_ended = 0
        active = 0
        peak = 0
        measured_batch_started = asyncio.Event()

        async def send(request):
            nonlocal warmups_ended, active, peak
            warming_up = len(sent) < warmup_count
            sent.append(json.loads(request.content)["prompt"])
            active += 1
            peak = max(peak, active)
            try:
                if warming_up:
                    await asyncio.sleep(0)
                    warmups_ended += 1
                    return httpx.Response(429)
                self.assertEqual(warmups_ended, warmup_count)
                if active == 4:
                    measured_batch_started.set()
                await asyncio.wait_for(measured_batch_started.wait(), timeout=1)
                return httpx.Response(200, headers=SSE_HEADERS, text=SUCCESS_STREAM)
            finally:
                active -= 1

        async with httpx.AsyncClient(transport=httpx.MockTransport(send), timeout=None) as client:
            warmup, measurement = await run_benchmark(client, ENDPOINT, "local-model", workload, 4, warmup_count, 2)
        self.assertEqual(peak, 4)
        self.assertEqual(sent, [*workload.prompts, *workload.prompts[:2], *workload.prompts])
        self.assertLessEqual(warmup.ended_at, measurement.started_at)
        report = build_report("local-model", workload, ServingMetadata(), 4, 2, warmup, measurement)
        self.assertEqual(
            report["warmup"]["outcomes"], {"success": 0, "rejected": warmup_count, "timeout": 0, "failed": 0},
        )
        self.assertEqual(
            report["measurement"]["outcomes"], {"success": count, "rejected": 0, "timeout": 0, "failed": 0},
        )


def fixture_report(concurrency):
    """Return either complete or partially unavailable synthetic comparison data."""
    workload = load_workload(WORKLOAD_PATH)
    warmup = Phase(START, START + timedelta(seconds=1), 1, (RequestResult(Outcome.SUCCESS),) * 2)
    if concurrency == 1:
        results = tuple(RequestResult(Outcome.SUCCESS, i / 16, i / 32, 2) for i in range(1, 17))
        duration = 16
        metadata = FIXTURE_METADATA
    else:
        results = (
            RequestResult(Outcome.SUCCESS, 0.125, completion_tokens=0),
            RequestResult(Outcome.SUCCESS, 0.25, 0.125),
            *([RequestResult(Outcome.REJECTED)] * 12),
            RequestResult(Outcome.TIMEOUT),
            RequestResult(Outcome.FAILED),
        )
        duration = 4
        metadata = ServingMetadata()
    measurement = Phase(warmup.ended_at, warmup.ended_at + timedelta(seconds=duration), duration, results)
    with patch("inference_lab.benchmark.report._client_versions", return_value=CLIENT_VERSIONS):
        return build_report("local-model", workload, metadata, concurrency, 130.0, warmup, measurement)


class BenchmarkExportTests(unittest.TestCase):
    def test_comparison_exports_match_fixtures(self):
        for concurrency in (1, 4):
            with self.subTest(concurrency=concurrency):
                fixture = FIXTURES / "benchmark" / f"run-concurrency-{concurrency}.json"
                self.assertEqual(fixture_report(concurrency), json.loads(fixture.read_text()))

    def test_rates_and_nearest_rank_percentiles(self):
        complete = fixture_report(1)["measurement"]
        self.assertEqual(complete["request_throughput_rps"], 1)
        self.assertEqual(complete["output_throughput_tokens_per_second"], 2)
        self.assertEqual(complete["latency_ms"], {"samples": 16, "p50": 500, "p95": 1000, "p99": 1000})
        self.assertEqual(complete["time_to_first_content_ms"], {"samples": 16, "p50": 250, "p95": 500, "p99": 500})
        partial = fixture_report(4)["measurement"]
        self.assertEqual(partial["outcomes"], {"success": 2, "rejected": 12, "timeout": 1, "failed": 1})
        self.assertEqual(partial["usage_samples"], 1)
        self.assertIsNone(partial["output_throughput_tokens_per_second"])

    def test_zero_usage_and_empty_timing_samples(self):
        workload = load_workload(WORKLOAD_PATH)
        warmup = Phase(START, START, 0, ())
        for result, expected_rate in (
            (RequestResult(Outcome.SUCCESS, 0.25, completion_tokens=0), 0),
            (RequestResult(Outcome.FAILED), None),
        ):
            phase = Phase(START, START + timedelta(seconds=1), 1, (result,))
            report = build_report("local-model", workload, ServingMetadata(), 1, 130, warmup, phase)
            self.assertEqual(report["measurement"]["output_throughput_tokens_per_second"], expected_rate)
            empty = {"samples": 0, "p50": None, "p95": None, "p99": None}
            self.assertEqual(report["measurement"]["time_to_first_content_ms"], empty)
            if expected_rate is None:
                self.assertEqual(report["measurement"]["latency_ms"], empty)
                self.assertEqual(report["measurement"]["request_throughput_rps"], 0)

    def test_workload_fingerprint_and_input_validation(self):
        workload = load_workload(WORKLOAD_PATH)
        self.assertEqual(len(workload.prompts), 16)
        self.assertEqual(workload.max_tokens, 32)
        self.assertEqual(workload.sha256, hashlib.sha256(WORKLOAD_PATH.read_bytes()).hexdigest())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            path.write_text('{"name":"broken","prompts":["hi"],"max_tokens":true}')
            with self.assertRaisesRegex(BenchmarkInputError, "positive integer"):
                load_workload(path)
            path.write_text('{"hardware":"remote CPU","software_versions":{"torch":"example"}}')
            self.assertEqual(
                load_serving_metadata(path), ServingMetadata(hardware="remote CPU", software_versions={"torch": "example"}),
            )
            path.write_text('{"device":false}')
            with self.assertRaisesRegex(BenchmarkInputError, "device"):
                load_serving_metadata(path)

    def test_report_replacement_keeps_previous_export_on_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "subdirectory" / "report.json"
            write_report(path, {"previous": True})
            with self.assertRaises(ValueError):
                write_report(path, {"unserializable": float("nan")})
            self.assertEqual(json.loads(path.read_text()), {"previous": True})
            self.assertEqual(list(path.parent.iterdir()), [path])
            report = fixture_report(1)
            write_report(path, report)
            self.assertEqual(json.loads(path.read_text()), report)

    def test_cli_rejects_invalid_options_before_running(self):
        args = [
            "--endpoint", str(ENDPOINT), "--model", "local-model", "--workload", str(WORKLOAD_PATH), "--output", "unused",
        ]
        cases = (
            ("--concurrency", "0"), ("--warmup-requests", "-1"), ("--timeout-seconds", "nan"),
            ("--output", str(WORKLOAD_PATH)),
        )
        for option, value in cases:
            with self.subTest(option=option), patch("sys.stderr"):
                with self.assertRaises(SystemExit) as error:
                    main([*args, option, value])
                self.assertEqual(error.exception.code, 2)


class BenchmarkLoopbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_cli_exports_same_workload_at_two_concurrency_levels(self):
        from completion_fixtures import completion_app, loopback_client
        from fake_backend import FakeBackend

        backend = FakeBackend()
        backend.model_info = replace(backend.model_info, context_window=256)
        app = completion_app(backend)
        async with loopback_client(app) as server:
            with tempfile.TemporaryDirectory() as directory:
                metadata_path = Path(directory) / "metadata.json"
                metadata_path.write_text(json.dumps(asdict(FIXTURE_METADATA)))
                for concurrency in (1, 4):
                    path = Path(directory) / f"concurrency-{concurrency}.json"
                    metadata_args = ["--metadata", str(metadata_path)] if concurrency == 1 else []
                    process = await asyncio.create_subprocess_exec(
                        sys.executable, "-m", "inference_lab.benchmark",
                        "--endpoint", str(server.base_url.join("/v1/completions")), "--model", "local-model",
                        "--workload", str(WORKLOAD_PATH), "--concurrency", str(concurrency), "--output", str(path),
                        "--server-metrics", *metadata_args,
                        env={**os.environ, "PYTHONPATH": str(ROOT / "src")},
                        stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                    )
                    try:
                        _, stderr = await asyncio.wait_for(process.communicate(), timeout=10)
                    finally:
                        if process.returncode is None:
                            process.kill()
                            await process.wait()
                    self.assertEqual(process.returncode, 0, stderr.decode())
                    raw = path.read_text()
                    report = json.loads(raw)
                    self.assertEqual(report["schema_version"], 1)
                    self.assertEqual(report["concurrency"], concurrency)
                    self.assertEqual(report["workload"]["sha256"], load_workload(WORKLOAD_PATH).sha256)
                    self.assertEqual(report["warmup"]["outcomes"]["success"], 2)
                    measurement = report["measurement"]
                    self.assertEqual(
                        measurement["outcomes"], {"success": 16, "rejected": 0, "timeout": 0, "failed": 0},
                    )
                    self.assertEqual(measurement["engine"]["scheduler"], "serial")
                    self.assertEqual(measurement["engine"]["mean_batch_size"], 1)
                    self.assertAlmostEqual(measurement["engine"]["decode_tokens_per_second"],
                                           16 / measurement["duration_seconds"])
                    self.assertEqual(measurement["usage_samples"], 16)
                    self.assertEqual(measurement["time_to_first_content_ms"]["samples"], 16)
                    self.assertEqual(measurement["request_throughput_rps"], 16 / measurement["duration_seconds"])
                    self.assertEqual(
                        measurement["output_throughput_tokens_per_second"], 32 / measurement["duration_seconds"],
                    )
                    expected_revision = FIXTURE_METADATA.revision if metadata_args else None
                    self.assertEqual(report["model"]["revision"], expected_revision)
                    self.assertNotIn(load_workload(WORKLOAD_PATH).prompts[0], raw)
                    self.assertNotIn("Hello world", raw)


class SchedulerBenchmarkTests(unittest.IsolatedAsyncioTestCase):
    async def test_individual_budgets_and_arrivals_only_apply_after_warmup(self):
        workload = replace(load_workload(WORKLOAD_PATH), prompts=("a", "b"),
                           token_budgets=(1, 3), arrival_offsets_ms=(0, 25))
        seen = []

        async def send(request):
            payload = json.loads(request.content)
            seen.append((payload["prompt"], payload["max_tokens"]))
            return httpx.Response(429)

        async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
            _, phase = await run_benchmark(client, ENDPOINT, "local-model", workload, 2, 1, 2)
        self.assertEqual(seen, [("a", 1), ("a", 1), ("b", 3)])
        self.assertGreaterEqual(phase.duration_seconds, 0.023)
        report = build_report("local-model", workload, ServingMetadata(), 2, 2, phase, phase)
        self.assertEqual(report["generation"]["token_budgets"], [1, 3])
        self.assertEqual(report["generation"]["arrival_offsets_ms"], [0, 25])

    def test_workload_schedules_are_validated(self):
        for name in ("decode", "prefill", "mixed", "staggered"):
            self.assertTrue(load_workload(WORKLOAD_PATH.with_name(name + ".json")).prompts)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.json"
            for options in ({"token_budgets": [1, 3]}, {"arrival_offsets_ms": [2, 1]},
                            {"token_budgets": [1]}, {"arrival_offsets_ms": [True, 2]}):
                path.write_text(json.dumps(dict(name="w", max_tokens=2, prompts=["a", "b"], **options)))
                with self.assertRaises(BenchmarkInputError):
                    load_workload(path)

    def test_server_counters_must_share_a_window(self):
        from inference_lab.benchmark.server_metrics import summarize
        before = {"instance_id": "a", "request_outcomes": {"success": 10}}
        for after in ({"instance_id": "b"}, {**before, "request_outcomes": {"success": 12}}):
            with self.assertRaises(BenchmarkInputError):
                summarize(before, after, 1.0, 1)
