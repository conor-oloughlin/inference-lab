"""Serve Prometheus text from a single recorder snapshot."""

from fastapi import APIRouter, Request
from fastapi.responses import PlainTextResponse

from inference_lab.metrics import HistogramSnapshot, MetricsSnapshot

router = APIRouter()
_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"


def _histogram(name: str, description: str, histogram: HistogramSnapshot) -> list[str]:
    lines = [f"# HELP {name} {description}", f"# TYPE {name} histogram"]
    for bucket in histogram.buckets:
        bound = "+Inf" if bucket.upper_bound_seconds is None else str(bucket.upper_bound_seconds)
        lines.append(f'{name}_bucket{{le="{bound}"}} {bucket.cumulative_count}')
    lines.extend((f"{name}_sum {histogram.sum_seconds}", f"{name}_count {histogram.count}"))
    return lines


def _render(snapshot: MetricsSnapshot) -> str:
    lines = [
        "# HELP inference_lab_requests_total Completion requests by outcome.",
        "# TYPE inference_lab_requests_total counter",
        *(f'inference_lab_requests_total{{outcome="{outcome}"}} {count}'
          for outcome, count in snapshot.request_outcomes.items()),
        "# HELP inference_lab_queue_depth Requests waiting for the inference worker.",
        "# TYPE inference_lab_queue_depth gauge",
        f"inference_lab_queue_depth {snapshot.queue_depth}",
        "# HELP inference_lab_generated_tokens_total Completion tokens observed by the scheduler.",
        "# TYPE inference_lab_generated_tokens_total counter",
        f"inference_lab_generated_tokens_total {snapshot.generated_tokens_total}",
        *_histogram("inference_lab_request_duration_seconds", "Duration of completion requests.",
                    snapshot.request_duration_seconds),
        *_histogram("inference_lab_queue_wait_seconds", "Time from admission to worker dispatch.",
                    snapshot.queue_wait_seconds),
    ]
    return "\n".join(lines) + "\n"


@router.get("/metrics", response_class=PlainTextResponse)
async def serving_metrics(request: Request) -> PlainTextResponse:
    return PlainTextResponse(_render(request.app.state.metrics.snapshot()), media_type=_CONTENT_TYPE)
