# MVP serving interfaces

This draft coordinates implementation of [IL-002](../stories.md#il-002-agree-on-serving-contracts). The [HTTP contract](../../docs/api-contract.md) specifies the client-facing wire format. The Python types in [serving contracts](../../src/inference_lab/contracts/__init__.py) specify the component boundaries. The [fixture directory](../../tests/fixtures/http/) contains representative request, success, and error bodies for the API and benchmark workstreams.

## Startup and readiness

The runtime workstream supplies a synchronous backend factory. It takes the operator-validated model configuration, opens the model and tokenizer, and returns a `Backend` only after loading succeeds. The API integration owns running initialization off the event loop and wiring the initialized backend into the scheduler. The factory and configuration stay outside the shared contracts so a test can supply a fake without loading PyTorch.

A backend exposes `ModelInfo(alias, revision, device, precision, context_window)` after startup. Bootstrap supplies the alias and keeps it consistent with model discovery and completion responses. The revision is the resolved checkpoint revision when available. Device and precision describe the loaded runtime. The public API exposes the alias and omits local checkpoint paths.

Readiness becomes true once the backend and scheduler can accept requests. It becomes false when either is unavailable or shutdown starts. Liveness only indicates that the HTTP process can respond. Once ready, `app.state.serving.snapshot` carries the registered model and `scheduler` together. During shutdown, stop admission, cancel queued and active work, wait for the active call to finish, and close the backend from the runtime worker.

## Request lifecycle

1. The HTTP handler validates the body and checks the model alias. It creates a request ID and absolute deadline in seconds using a monotonic clock. The scheduler receives a `GenerationRequest` with the raw prompt and requested output limit.
2. `Scheduler.submit` is called on the HTTP event loop. It does not block. It returns one `ScheduledGeneration` handle per accepted request or raises `GenerationError` immediately for a full queue or unavailable worker.
3. The scheduler owns one inference worker and a bounded waiting queue. The waiting limit excludes all reserved active slots. The scheduler arms a timer on the consumer's event loop for each admitted deadline and disarms it when the request reaches a terminal outcome. The worker also checks the deadline before tokenization, before generation, and before committing its result after cleanup. It checks the output budget before calling `Backend.prepare` to tokenize the prompt without truncation. Before calling generation, it checks the prompt budget and combined context length using `PreparedPrompt.prompt_tokens` and the requested output budget. The token count includes special tokens that the backend supplies as part of its actual input.
4. The worker iterates `Backend.generate` in serial mode or drives `StepBackend` in batch modes off the event loop. See [decision 0008](../decisions/0008-iteration-scheduling.md). It publishes ordered `TextDelta` events, then one `GenerationFinished` with final usage on success. `TextDelta.completion_tokens` is a cumulative count of model-generated tokens, independent of the number of characters in the text. A backend may report an empty text delta as tokens accumulate. The API sends only non-empty deltas as content. The scheduler bridges results back to the event loop through an eight-delta buffer per handle. Cancellation and expiry both wake a worker blocked on that buffer.
5. The API uses one async iterator per handle. JSON handlers accumulate text and use the finish event for usage. Streaming handlers wait for the first non-empty text delta or successful finish before sending headers so validation and early backend errors can still use their HTTP status. After headers, failures become an error event. On disconnect, the handler calls `cancel()` even if it never began consuming the handle.

## Failures and resource ownership

`ScheduledGeneration.cancel()` is idempotent and returns promptly. Cancelling or expiring a waiting request frees its queue slot immediately and prevents backend execution. For active work the scheduler sets the thread-safe cancellation event. The backend checks it at supported stopping points. Closing the HTTP request or expiring a deadline can finish the client response before the backend exits. The worker slot remains occupied until the backend call and iterator unwind, including any tokenization already in progress.

The scheduler owns the first logical terminal outcome and releases its resources once. A deadline reported to the client remains a timeout even if the backend subsequently raises a cancellation error. Unexpected backend exceptions map to `Failure.BACKEND` before crossing the boundary. Only stable codes and sanitized messages reach clients. Keep prompt and output contents out of metrics and logs by default.

The backend owns token accounting. The scheduler forwards the backend totals and does not retokenize output or count network chunks as tokens. A failed backend iterator never yields a successful finish event. Usage on failures may be unavailable to the API and benchmark runner.

## Metrics ownership

Define metric names and histogram buckets in the measurement workstream. Keep the recorder independent of HTTP and model libraries.

| Recorded value | Owner | When to record |
| --- | --- | --- |
| Request outcome and latency | API | Once per completion request, including rejected and disconnected requests. Measure monotonic time from handler entry through final response or stream termination. |
| Queue depth | Scheduler | On queue changes. Count waiting entries and exclude active work. |
| Queue wait | Scheduler | When the worker starts a request, including immediate dispatch. Measure time from admission to dispatch. |
| Generated tokens | Scheduler | Count deltas in backend-reported cumulative completion tokens. Include observed tokens from failed or cancelled execution and reconcile a successful run with its final usage. |

Use only enumerated, bounded outcome labels. Do not use request IDs, raw prompts, completion text, paths, or any other unbounded request fields as labels.

`ServingMetrics.snapshot()` returns an immutable `MetricsSnapshot` in
`inference_lab.metrics`. Version 1 includes the recorder instance ID, UTC
`started_at` and `collected_at` timestamps, `request_outcomes`, `queue_depth`,
`generated_tokens_total`, `request_duration_seconds`, and `queue_wait_seconds`.
Each histogram contains a count, a sum in seconds, and inclusive cumulative
buckets. The final bucket uses `None` as its upper bound and contains all
observations. Outcomes and histograms accumulate from `started_at`. Compare
deltas within the same `instance_id` for shorter windows. The Prometheus name
and label contract is in the [HTTP reference](../../docs/api-contract.md#serving-metrics).

## Local verification and handoffs

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

- **Runtime and scheduler.** Implement against the backend and scheduler protocols. The deterministic fake backend in [tests](../../tests/fake_backend.py) enables tests for token accounting, length limits, cooperative cancellation, and backend failure.
- **API and measurement.** Use the fixture response and event sequence as the starting point for HTTP and benchmark tests. Verify the running server with the OpenAI Python SDK in IL-005 and IL-006.
- **Integration.** Wire readiness and lifecycle tracking into the server and exercise the full cancellation and metrics paths against a real backend when available.
