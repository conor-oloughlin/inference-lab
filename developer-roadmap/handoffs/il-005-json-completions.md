# IL-005 handoff — JSON completions

[Story](../stories.md#il-005-request-a-json-completion) · [HTTP contract](../../docs/api-contract.md)

Branch `feat/il-005-json-completions` starts from the IL-007 merge. The API workstream owns the JSON completion handler. IL-008 owns scheduler deadline enforcement and disconnect detection. IL-006 owns streaming.

## Integration

- Call `POST /v1/completions` with the alias from discovery, one prompt string, and a positive `max_tokens`. Omit `stream` or send `false`.
- The route validates the JSON body, uses the current serving snapshot, and sends a monotonic deadline 120 seconds after submission. It returns backend usage from the finish event and maps submission and generation failures to sanitized HTTP errors. Cancellation of the server-side request task signals the scheduler handle.
- With the IL-007 scheduler, the deadline is checked at dispatch. The scheduler from [IL-008 PR #8](https://github.com/conor-oloughlin/inference-lab/pull/8) also enforces it during queueing and execution. HTTP disconnect detection remains an integration task for the scheduler and streaming workstreams.

## Verification

- `PYTHONPATH=src python -m unittest discover -s tests` passed all 80 tests on Python 3.13 with both API extras. The loopback Uvicorn test used OpenAI Python SDK 2.54.0 and the real scheduler with a deterministic backend.
- A temporary copy with the IL-008 scheduler and scheduler tests at `02d6577` passed all 89 tests.
- The CLI loaded the pinned SmolLM2-135M-Instruct checkpoint on arm64 CPU with Python 3.11.5, PyTorch 2.6.0, and Transformers 4.57.6. The SDK discovered `smollm2-135m` and returned `length`, 19 prompt tokens, and 8 completion tokens. Liveness, readiness, an HTTP 400 token-limit response, and clean shutdown were verified.
