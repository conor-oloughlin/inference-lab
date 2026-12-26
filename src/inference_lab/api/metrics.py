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
        *_histogram("inference_lab_first_token_seconds", "Admission to first observed output token.",
                    snapshot.first_token_seconds),
        *_histogram("inference_lab_inter_token_seconds", "Interval between observed generation tokens.",
                    snapshot.inter_token_seconds),
    ]
    engine = snapshot.engine
    for field, kind, help_text in (
        ("active_sequences", "gauge", "Currently occupied slots."),
        ("max_batch_size", "gauge", "Maximum simultaneous sequences."),
        ("kv_used_tokens", "gauge", "Valid tokens in managed cache slots."),
        ("kv_capacity_tokens", "gauge", "Token capacity of the managed cache."),
        ("kv_allocated_bytes", "gauge", "Bytes reserved for managed keys and values."),
        ("steps", "counter", "Executed forward passes."),
        ("batch_rows", "counter", "Sum of row counts over forward passes."),
        ("prefill_tokens", "counter", "Prompt tokens processed, excluding padding."),
        ("decode_tokens", "counter", "Incremental decode tokens after prefill."),
    ):
        name = "inference_lab_" + field + ("_total" if kind == "counter" else "")
        lines.extend((f"# HELP {name} {help_text}", f"# TYPE {name} {kind}", f"{name} {getattr(engine, field)}"))
    return "\n".join(lines) + "\n"


@router.get("/metrics", response_class=PlainTextResponse)
async def serving_metrics(request: Request) -> PlainTextResponse:
    return PlainTextResponse(_render(request.app.state.metrics.snapshot()), media_type=_CONTENT_TYPE)
