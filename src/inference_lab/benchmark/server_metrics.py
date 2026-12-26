"""Optional server-side counters for benchmarks on an isolated Inference Lab host."""

from math import isfinite

import httpx

from .inputs import BenchmarkInputError


async def read_snapshot(client: httpx.AsyncClient, endpoint: httpx.URL) -> dict:
    try:
        response = await client.get(endpoint.copy_with(path="/api/lab/metrics", query=None), timeout=5)
        response.raise_for_status()
        data = response.json()
    except (httpx.HTTPError, ValueError) as error:
        raise BenchmarkInputError("Could not read /api/lab/metrics. Check the server or omit --server-metrics.") from error
    if not isinstance(data, dict) or data.get("schema_version") != 1 or "engine" not in data:
        raise BenchmarkInputError("The server does not expose scheduler metrics.")
    return data


def summarize(before: dict, after: dict, duration: float, attempts: int) -> dict:
    """Use measurement deltas only and refuse restart or unrelated request counts."""
    def delta(old, new):
        value = new - old
        if not isfinite(value) or value < 0:
            raise BenchmarkInputError("Server counters reset during measurement.")
        return value

    def mean_ms(field):
        start, end = before[field], after[field]
        count = delta(start["count"], end["count"])
        total = delta(start["sum_seconds"], end["sum_seconds"])
        return total * 1000 / count if count else None

    try:
        if before["instance_id"] != after["instance_id"]:
            raise BenchmarkInputError("Server restarted during measurement.")
        observed = delta(sum(before["request_outcomes"].values()), sum(after["request_outcomes"].values()))
        if observed != attempts:
            raise BenchmarkInputError("Server outcomes do not match attempts. Repeat on an isolated server.")
        start, end = before["engine"], after["engine"]
        if end["scheduler"] not in ("serial", "fixed", "continuous"):
            raise BenchmarkInputError("Unsupported server scheduler.")
        steps = delta(start["steps"], end["steps"])
        rows = delta(start["batch_rows"], end["batch_rows"])
        samples = delta(start["kv_token_samples"], end["kv_token_samples"])
        capacity = end["kv_capacity_tokens"]
        settings = ("max_batch_size", "batch_window_ms", "prefill_chunk_tokens", "kv_allocated_bytes")
        return {
            "scheduler": end["scheduler"],
            **{key: delta(0, end[key]) for key in settings},
            "mean_batch_size": rows / steps if steps else None,
            "mean_kv_utilization": samples / (steps * capacity) if steps and capacity else None,
            "mean_first_token_ms": mean_ms("first_token_seconds"),
            "mean_inter_token_ms": mean_ms("inter_token_seconds"),
            "mean_queue_wait_ms": mean_ms("queue_wait_seconds"),
            **{
                key + "_per_second": delta(start[key], end[key]) / duration if duration else None
                for key in ("prefill_tokens", "decode_tokens")
            },
        }
    except (AttributeError, TypeError, KeyError, OverflowError) as error:
        raise BenchmarkInputError("Invalid scheduler metrics from the serving host.") from error
