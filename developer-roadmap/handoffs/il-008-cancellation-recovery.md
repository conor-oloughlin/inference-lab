# IL-008 — Cancellation and failure recovery

[Story](../stories.md#il-008-cancel-and-recover-from-failed-requests) · [Serving contract](../contracts/serving.md) · [HTTP contract](../../docs/api-contract.md)

## Scheduler and API integration

- `feat/il-008-cancellation-recovery` builds on the IL-007 merge. The scheduler uses `GenerationRequest.deadline` to expire waiting requests and signal active cancellation on the consumer's event loop. Only the worker releases the active slot after backend work and iterator cleanup finish.
- IL-005 supplies an absolute deadline in seconds using `time.monotonic()` and maps `Failure.TIMEOUT` to HTTP 504 with `request_timeout`. Once a handler has a handle, call `ScheduledGeneration.cancel()` on disconnect, including while waiting for the first result or before starting iteration. Cancellation needs no response to a disconnected client.
- IL-006 sends the documented HTTP error before headers or one SSE error envelope after headers, then closes the failed stream without `[DONE]`. Loopback checks on the IL-006 branch passed for disconnects and timeouts before headers and after the first content chunk. Each request signaled cancellation, and a subsequent completion succeeded after the worker cleaned up. See the [IL-006 handoff](il-006-streaming.md) for the HTTP evidence.

## Verification

- `PYTHONPATH=src python -m unittest discover -s tests` passed all 78 tests with the API test extras. The 18 scheduler tests passed in 30 consecutive runs.
- An offline smoke test with the pinned SmolLM2-135M-Instruct checkpoint cancelled active work after the first nonempty text delta. The next admitted request finished with 4 prompt tokens, 12 completion tokens, and reason `length`. It ran on arm64 CPU with float32, Python 3.11.5, PyTorch 2.6.0, and Transformers 4.57.6.
