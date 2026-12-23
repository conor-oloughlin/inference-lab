"""Collect bounded serving metrics and expose consistent snapshots."""

from bisect import bisect_left
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import accumulate
from threading import Lock
from types import MappingProxyType
from typing import get_args
from uuid import uuid4

from inference_lab.contracts import RequestOutcome

_OUTCOMES = get_args(RequestOutcome)
_BUCKET_BOUNDS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)


@dataclass(frozen=True, slots=True)
class HistogramBucket:
    """An inclusive upper bound in seconds, with None representing infinity."""

    upper_bound_seconds: float | None
    cumulative_count: int


@dataclass(frozen=True, slots=True)
class HistogramSnapshot:
    """Duration observations since the recorder started."""

    count: int
    sum_seconds: float
    buckets: tuple[HistogramBucket, ...]


@dataclass(frozen=True, slots=True)
class MetricsSnapshot:
    """Versioned counters, gauge, and duration histograms from one collection."""

    schema_version: int
    instance_id: str
    started_at: datetime
    collected_at: datetime
    request_outcomes: Mapping[RequestOutcome, int]
    queue_depth: int
    generated_tokens_total: int
    request_duration_seconds: HistogramSnapshot
    queue_wait_seconds: HistogramSnapshot


class _Histogram:
    def __init__(self) -> None:
        self._counts = [0] * (len(_BUCKET_BOUNDS) + 1)
        self._sum_seconds = 0.0

    def observe(self, seconds: float) -> None:
        self._counts[bisect_left(_BUCKET_BOUNDS, seconds)] += 1
        self._sum_seconds += seconds

    def snapshot(self) -> HistogramSnapshot:
        buckets = tuple(
            HistogramBucket(bound, count)
            for bound, count in zip((*_BUCKET_BOUNDS, None), accumulate(self._counts), strict=True)
        )
        return HistogramSnapshot(buckets[-1].cumulative_count, self._sum_seconds, buckets)


class ServingMetrics:
    """Implement MetricsRecorder for one serving instance and its worker."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._instance_id = uuid4().hex
        self._started_at = datetime.now(UTC)
        self._request_outcomes: dict[RequestOutcome, int] = dict.fromkeys(_OUTCOMES, 0)
        self._queue_depth = 0
        self._generated_tokens = 0
        self._request_duration = _Histogram()
        self._queue_wait = _Histogram()

    def record_request(self, outcome: RequestOutcome, duration_seconds: float) -> None:
        with self._lock:
            self._request_outcomes[outcome] += 1
            self._request_duration.observe(duration_seconds)

    def set_queue_depth(self, depth: int) -> None:
        with self._lock:
            self._queue_depth = depth

    def record_queue_wait(self, duration_seconds: float) -> None:
        with self._lock:
            self._queue_wait.observe(duration_seconds)

    def record_generated_tokens(self, count: int) -> None:
        with self._lock:
            self._generated_tokens += count

    def snapshot(self) -> MetricsSnapshot:
        """Copy a single view without retaining the lock while rendering it."""
        with self._lock:
            return MetricsSnapshot(
                schema_version=1,
                instance_id=self._instance_id,
                started_at=self._started_at,
                collected_at=datetime.now(UTC),
                request_outcomes=MappingProxyType(self._request_outcomes.copy()),
                queue_depth=self._queue_depth,
                generated_tokens_total=self._generated_tokens,
                request_duration_seconds=self._request_duration.snapshot(),
                queue_wait_seconds=self._queue_wait.snapshot(),
            )
