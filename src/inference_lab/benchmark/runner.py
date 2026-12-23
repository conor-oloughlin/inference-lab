"""Run warm-up and measurement as distinct bounded request phases."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import cycle
from time import monotonic

import httpx

from .client import RequestResult, measure_request
from .inputs import Workload


@dataclass(frozen=True)
class Phase:
    started_at: datetime
    ended_at: datetime
    duration_seconds: float
    results: tuple[RequestResult, ...]


async def _run_phase(
    prompts: Iterable[str],
    worker_count: int,
    request: Callable[[str], Awaitable[RequestResult]],
) -> Phase:
    pending = iter(prompts)
    results = []

    async def run_requests() -> None:
        # Each worker takes the next prompt before yielding to the HTTP client.
        for prompt in pending:
            results.append(await request(prompt))

    started_at = datetime.now(UTC)
    if worker_count == 0:
        return Phase(started_at, started_at, 0.0, ())
    started = monotonic()
    async with asyncio.TaskGroup() as tasks:
        for _ in range(worker_count):
            tasks.create_task(run_requests())
    duration = monotonic() - started
    return Phase(started_at, datetime.now(UTC), duration, tuple(results))


async def run_benchmark(
    client: httpx.AsyncClient,
    endpoint: httpx.URL,
    model: str,
    workload: Workload,
    concurrency: int,
    warmup_requests: int,
    timeout_seconds: float,
) -> tuple[Phase, Phase]:
    """Reuse the HTTP client while keeping warm-up outside the measurement window."""
    async def request(prompt: str) -> RequestResult:
        return await measure_request(client, endpoint, model, prompt, workload.max_tokens, timeout_seconds)

    warmup_prompts = (prompt for prompt, _ in zip(cycle(workload.prompts), range(warmup_requests)))
    warmup = await _run_phase(warmup_prompts, min(concurrency, warmup_requests), request)
    measurement = await _run_phase(workload.prompts, min(concurrency, len(workload.prompts)), request)
    return warmup, measurement
