"""Summarize measured requests and publish the versioned JSON export."""

import json
import platform
from collections import Counter
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from math import ceil
from pathlib import Path
from tempfile import NamedTemporaryFile

from .client import Outcome
from .inputs import ServingMetadata, Workload
from .runner import Phase


def _phase_summary(phase: Phase) -> dict:
    counts = Counter(result.outcome for result in phase.results)
    return {
        "started_at": phase.started_at.isoformat().replace("+00:00", "Z"),
        "ended_at": phase.ended_at.isoformat().replace("+00:00", "Z"),
        "duration_seconds": phase.duration_seconds,
        "outcomes": {outcome.value: counts[outcome] for outcome in Outcome},
    }


def _percentiles_ms(samples: list[float]) -> dict:
    samples.sort()
    count = len(samples)
    return {
        "samples": count,
        **{
            f"p{percentile}": samples[ceil(count * percentile / 100) - 1] * 1000 if count else None
            for percentile in (50, 95, 99)
        },
    }


def _measurement_summary(phase: Phase) -> dict:
    successes = [result for result in phase.results if result.outcome is Outcome.SUCCESS]
    usage = [result.completion_tokens for result in successes if result.completion_tokens is not None]
    duration = phase.duration_seconds
    has_all_usage = bool(successes) and len(usage) == len(successes)
    return {
        **_phase_summary(phase),
        **({"engine": phase.engine} if phase.engine is not None else {}),
        "request_throughput_rps": len(successes) / duration if duration else None,
        "output_throughput_tokens_per_second": sum(usage) / duration if duration and has_all_usage else None,
        "usage_samples": len(usage),
        "latency_ms": _percentiles_ms([
            result.latency_seconds for result in successes if result.latency_seconds is not None
        ]),
        "time_to_first_content_ms": _percentiles_ms([
            result.first_content_seconds for result in successes if result.first_content_seconds is not None
        ]),
    }


def _client_versions() -> dict[str, str | None]:
    try:
        project_version = version("inference-lab")
    except PackageNotFoundError:
        project_version = None
    return {"python": platform.python_version(), "httpx": version("httpx"), "inference_lab": project_version}


def build_report(
    model_alias: str,
    workload: Workload,
    serving_metadata: ServingMetadata,
    concurrency: int,
    timeout_seconds: float,
    warmup: Phase,
    measurement: Phase,
) -> dict:
    server = asdict(serving_metadata)
    model = {
        "alias": model_alias,
        "checkpoint_id": server.pop("checkpoint_id"),
        "revision": server.pop("revision"),
    }
    return {
        "schema_version": 1,
        "model": model,
        "server": server,
        "client": {"software_versions": _client_versions()},
        "workload": {"name": workload.name, "sha256": workload.sha256, "prompt_count": len(workload.prompts)},
        "generation": {
            "max_tokens": workload.max_tokens,
            **({"token_budgets": list(workload.token_budgets)} if workload.token_budgets else {}),
            **({"arrival_offsets_ms": list(workload.arrival_offsets_ms)} if workload.arrival_offsets_ms else {}),
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        "concurrency": concurrency,
        "timeout_seconds": timeout_seconds,
        "warmup": _phase_summary(warmup),
        "measurement": _measurement_summary(measurement),
    }


def write_report(path: Path, report: dict) -> None:
    """Publish a complete export even when replacing the results of a prior run."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            json.dump(report, output, indent=2, allow_nan=False)
            output.write("\n")
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
