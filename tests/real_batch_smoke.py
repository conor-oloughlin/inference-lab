"""Opt-in integration checks, kept outside deterministic test discovery.

Run with PYTHONPATH=src:tests python tests/real_batch_smoke.py --device mps.
Only cached models are used when HF_HUB_OFFLINE=1 is set.
"""

import argparse
import asyncio
import json
from dataclasses import replace
from pathlib import Path
from time import monotonic

import httpx

from completion_fixtures import loopback_client
from inference_lab.api import ServingResources, create_app
from inference_lab.benchmark.inputs import load_workload
from inference_lab.benchmark.runner import run_benchmark
from inference_lab.config import Device, Precision, load_config
from inference_lab.metrics import ServingMetrics
from inference_lab.runtime import load_backend, load_step_backend
from inference_lab.scheduler import BatchPolicy, InferenceScheduler, SchedulerLimits

ENDPOINT = httpx.URL("/v1/completions")
ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ["The capital of France is", "The largest planet in the solar system is",
           "The school opened in 1905. " * 25 + "The school opened in", "Explain how a compass works in one sentence."]


def app_for(config, policy):
    backend = load_backend(config) if policy.mode == "serial" else load_step_backend(config, policy.capacity)
    metrics = ServingMetrics()

    def initialize():
        worker = InferenceScheduler(backend, SchedulerLimits(), policy=policy, metrics=metrics)
        return ServingResources(worker.model_info, worker.available, worker.close, worker)

    return create_app(initialize, metrics=metrics)


async def check_overlap(client, alias):
    payload = dict(model=alias, prompt=PROMPTS[0], max_tokens=64, stream=True)
    async with client.stream("POST", ENDPOINT, json=payload) as response:
        response.raise_for_status()
        # Keep the stream iterator alive while the second HTTP request runs.
        lines = response.aiter_lines()
        async for line in lines:
            if line.startswith("data: ") and json.loads(line[6:])["choices"][0]["text"]:
                break
        else:
            raise AssertionError("Expected streamed content.")
        start = monotonic()
        short = await client.post(ENDPOINT, json=dict(model=alias, prompt=PROMPTS[1], max_tokens=2))
        short.raise_for_status()
        live = (await client.get("/api/lab/metrics")).json()
        assert live["engine"]["active_sequences"] >= 1, live
        print("Short request completed during active stream in", round(1000 * (monotonic() - start)), "ms")
    # Disconnect mid-generation, then wait for actual worker cleanup.
    async with asyncio.timeout(5):
        while (await client.get("/api/lab/metrics")).json()["engine"]["active_sequences"]:
            await asyncio.sleep(0.01)


async def check(config):
    reference = None
    for mode in ("serial", "fixed", "continuous"):
        policy = BatchPolicy(mode, 4, 5, 32)
        app = app_for(config, policy)
        async with loopback_client(app) as client:
            client.timeout = 60
            alias = config.public_alias
            responses = await asyncio.gather(*(
                client.post(ENDPOINT, json=dict(model=alias, prompt=p, max_tokens=budget))
                for p, budget in zip(PROMPTS, (8, 6, 4, 7), strict=True)
            ))
            results = []
            for response in responses:
                response.raise_for_status()
                data = response.json()
                results.append((data["choices"][0], data["usage"]))
            if reference is None:
                reference = results
            assert results == reference, f"Greedy output or usage differed in {mode}"
            if mode == "continuous":
                await check_overlap(client, alias)
            workload = load_workload(ROOT / "benchmarks/workloads/short-prompts.json")
            workload = replace(workload, prompts=tuple(PROMPTS * 2), max_tokens=6)
            _, run = await run_benchmark(client, ENDPOINT, alias, workload, 4, 1, 60, server_metrics=True)
            assert all(r.outcome == "success" and r.completion_tokens for r in run.results)
            assert run.engine["scheduler"] == mode
            if mode != "serial":
                assert run.engine["mean_batch_size"] > 1
                assert 0 < run.engine["mean_kv_utilization"] <= 1
            print(alias, config.device, mode, "JSON parity and 8 SSE completions OK, mean rows",
                  round(run.engine["mean_batch_size"], 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=Device, choices=list(Device), default=Device.CPU)
    parser.add_argument("--profile", default="configs/smollm2-135m.toml")
    parser.add_argument("--float32", action="store_true")
    args = parser.parse_args()
    profile = replace(load_config(args.profile), device=args.device)
    if args.float32:
        profile = replace(profile, precision=Precision.FLOAT32)
    asyncio.run(check(profile))
