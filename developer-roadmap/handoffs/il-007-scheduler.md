# IL-007 handoff — Bounded scheduling

[Story](../stories.md#il-007-bound-queued-work-and-generation) · [Serving interfaces](../contracts/serving.md) · [Decision 0004](../decisions/0004-bounded-inference-scheduler.md)

## Integration

- The server loads the configured backend and starts its worker when an operator passes a model profile. See the [quickstart](../../docs/getting-started.md) for the profile flag, queue capacity, and token budgets.
- IL-005 can read one `app.state.serving.snapshot` for both the registered model and `snapshot.scheduler`. Validate the alias against that registration and submit on the event loop. Immediate overload and readiness errors come from submission. `Failure.TOKEN_LIMIT` arrives through the handle iterator. Use the [HTTP contract](../../docs/api-contract.md) to map these outcomes.
- IL-008 can build on the existing cancellation event, bounded result buffer, and worker-owned iterator teardown. IL-007 checks deadlines at dispatch. Add queued expiry timers and active deadline handling, then verify HTTP disconnect behavior with IL-006. Preserve the first terminal outcome and keep the active slot reserved until model work has unwound.

## Verification

- All 69 deterministic tests passed with Python 3.13 and the API test extras. The 19 scheduler and probe tests also passed in 30 consecutive runs.
- A loopback Uvicorn smoke check used the pinned SmolLM2-135M-Instruct profile with its device set to CPU. Liveness, readiness, and discovery returned HTTP 200 and discovery reported the alias `smollm2-135m`. A probe-only run returned HTTP 200 for liveness and HTTP 503 for readiness and discovery. Both runs shut down cleanly.
- The same backend and scheduler completed two requests admitted together. Each used five prompt tokens, generated twelve tokens, and finished with reason `length`. The real run used arm64 CPU, float32, Python 3.11.5, PyTorch 2.6.0, and Transformers 4.57.6. MPS generation remains to be verified in IL-003.
- Branch `codex/il-007-scheduler` is based on `main` at `c43ecc7`. The IL-007 and IL-004 progress rows can advance to Done once this integration merges.
