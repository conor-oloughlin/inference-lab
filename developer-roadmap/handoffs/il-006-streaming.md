# IL-006 — Streaming completions

[Story](../stories.md#il-006-stream-a-completion) · [HTTP contract](../../docs/api-contract.md#streaming-completions)

`codex/il-006-streaming` builds on the IL-005 and IL-008 merges. Streaming uses the first non-empty text delta or successful finish to start the SSE response. The route sends the backend's usage totals when requested. HTTP disconnects cancel the scheduler handle in both completion modes.

## Verification

`PYTHONPATH=src python -m unittest discover -s tests` passed all 104 tests with the API and test extras on Python 3.13.5. The SDK tests used OpenAI Python SDK 2.54.0 against loopback Uvicorn. They verified ordered text, finish and usage chunks, clean termination, and `APIError` after a streamed backend failure.

| IL-008 check | Loopback result |
| --- | --- |
| Disconnect before headers | The connection closed while the worker waited to emit its first event. The scheduler signaled cancellation without sending response headers. Verified for both JSON and SSE. |
| Disconnect after the first content chunk | The client received text while the worker was still running, closed the stream, and the scheduler signaled cancellation. |
| Timeout before headers | HTTP 504 with the `request_timeout` JSON error. |
| Timeout after the first content chunk | HTTP 200 followed by one `request_timeout` SSE error and the end of the stream without `[DONE]`. |

In all four cases the gated fake backend received the cancellation signal, and the next request completed successfully after worker cleanup. These checks used the real scheduler with a deterministic backend. Close IL-008 after IL-006 merges.
