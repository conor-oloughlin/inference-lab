"""Run warm-up and measurement as distinct bounded request phases."""

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from time import monotonic

import httpx

from .client import RequestResult, measure_request
from .inputs import Workload
from .server_metrics import read_snapshot, summarize


@dataclass(frozen=True)
class Phase:
    started_at: datetime
    ended_at: datetime
    duration_seconds: float
    results: tuple[RequestResult, ...]
    engine: dict | None = None


async def _run_phase(
    indices: Iterable[int],
    worker_count: int,
    request: Callable[[int], Awaitable[RequestResult]],
    offsets: tuple[int, ...] = (),
) -> Phase:
    pending = iter(indices)
    results = []

    async def run_requests() -> None:
        # Each worker takes the next prompt before yielding to the HTTP client.
        for index in pending:
            if offsets:
                delay = started + offsets[index] / 1000 - monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            results.append(await request(index))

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
    *, server_metrics: bool = False,
) -> tuple[Phase, Phase]:
    """Reuse the HTTP client while keeping warm-up outside the measurement window."""
    async def request(index: int) -> RequestResult:
        budget = workload.token_budgets[index] if workload.token_budgets else workload.max_tokens
        return await measure_request(client, endpoint, model, workload.prompts[index], budget, timeout_seconds)

    size = len(workload.prompts)
    warmup_indices = (i % size for i in range(warmup_requests))
    warmup = await _run_phase(warmup_indices, min(concurrency, warmup_requests), request)
    before = await read_snapshot(client, endpoint) if server_metrics else None
    measurement = await _run_phase(range(size), min(concurrency, size), request, workload.arrival_offsets_ms)
    if before is not None:
        after = await read_snapshot(client, endpoint)
        engine = summarize(before, after, measurement.duration_seconds, size)
        measurement = replace(measurement, engine=engine)
    return warmup, measurement
