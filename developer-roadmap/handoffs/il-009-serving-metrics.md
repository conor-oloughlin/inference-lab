# IL-009 · Serving metrics

[Story](../stories.md#il-009-expose-serving-metrics)

Codex implemented IL-009 on `feature/il-009-serving-metrics` from `e21458c`.
`GET /metrics` works before model readiness and while the scheduler is busy.
The API records each completion outcome at the response boundary. The scheduler
records waiting depth, admission-to-dispatch time, and backend-reported tokens.

## Verification

`PYTHONPATH=src python -m unittest discover -s tests` passed all 108 tests with
the API test extras on Python 3.13. The serving tests used deterministic
backends, including the SDK and disconnect checks against loopback Uvicorn.

## IL-014 handoff

Read `app.state.metrics.snapshot()` for the version-1 snapshot. Use `instance_id`
to detect recorder resets and `collected_at` to compare samples within an
instance. Use deltas in the outcome and generated-token counters for rates and
histogram buckets for approximate percentiles. The typed snapshot and
Prometheus scrape share the same recorder. See the
[serving contract](../contracts/serving.md#metrics-ownership) for the field
semantics. IL-014 owns the browser route and its JSON representation.
