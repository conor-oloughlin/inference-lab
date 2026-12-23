# IL-004 implementation plan — Discover the loaded model and check readiness

**Review status** Approved · **Workstream** `api` · **Suggested branch** `feat/il-004-discovery-readiness`

Implement the first HTTP endpoints. Clients can tell whether the process is alive, whether it can accept inference work, and which alias to use for a later completion. The API can be built and tested against an injected fake before the real runtime and scheduler are wired together.

[User story and acceptance criteria](../stories.md#il-004-discover-the-loaded-model-and-check-readiness) · [Requirements](../requirements.md) · [Current handoffs](../progress.md)

## Starting point and boundaries

- Build from the IL-002 contract in [PR #1](https://github.com/conor-oloughlin/inference-lab/pull/1). Recheck the merged contract before branching. Implement in parallel with [IL-003](../stories.md#il-003-run-a-model-on-mps-or-cpu) using fakes. Final readiness verification depends on the IL-003 runtime and IL-007 scheduler.
- Own the app factory, the lifecycle state read by HTTP handlers, the three routes below, and the corresponding tests and documentation. Reuse the established `ModelInfo` type and the error envelope.
- Completions, SSE, queue implementation, and metrics collection belong to later stories. Exercise a blocked fake worker in tests without publishing a fake inference route.

## 1. Define app options and a single status source

1. Use a small FastAPI app factory with an injectable serving state or initializer. It should be importable and testable without PyTorch, model downloads, or a real scheduler. Add API and API-test dependencies in separate optional groups. Preserve the repository's deterministic test entry point and document how to install and run API tests.
2. For a local entry point, collect bind host and port into a typed options object with documented defaults of `127.0.0.1` and `8000`. Accept explicit CLI overrides with an early validation error for an invalid port. Keep these independent of the model profile. A future server TOML section can feed the same options type without changing route code. Keep single-process serving until the scheduler and deployment work define process ownership.
3. Represent lifecycle with a small string enum and an immutable snapshot. A suggested set is `STARTING`, `READY`, `UNAVAILABLE`, and `STOPPING`. Keep `ModelInfo` and the model registration time in the snapshot when ready. Publish one complete snapshot on the event loop so health and discovery cannot observe partially initialized data. A full queue is a capacity signal handled by request admission.
4. Bootstrap supplies the alias through the runtime's `ModelInfo`. Return that exact value from discovery. Keep the model-selection predicate or service reusable by IL-005 so both routes use the same source. Reuse known failure codes such as `Failure.NOT_READY`. Use named constants for shared defaults and wire values. Leave literal paths and one-off values at their natural declaration site.

## 2. Implement lifecycle handling

- Use FastAPI lifespan to own startup and shutdown resources. Initialize the snapshot to starting and launch a retained initialization task before yielding so liveness can respond while loading runs. Run the synchronous model load off the event loop. Awaiting the model load before yielding would delay all HTTP requests, including liveness. See [FastAPI lifespan documentation](https://fastapi.tiangolo.com/advanced/lifespan/).
- Publish ready only after a backend is loaded **and** a scheduler worker is accepting submissions. Take this availability from the scheduler integration rather than inferring it from queue length. Treat unavailable or failed initialization as unready and keep liveness available while the HTTP process can respond. Use actionable, sanitized operator diagnostics. A loaded model without an available worker remains unready.
- On shutdown, publish stopping before stopping admission. A startup task that completes late must be prevented from publishing ready after shutdown begins. Coordinate scheduler shutdown and cancellation with IL-007 and IL-008. Keep ownership of any in-flight load off the request path. Await its completion or arrange owned cleanup so a late backend is closed exactly once. Cancelling the async wait around a blocking thread does not stop the load itself.
- Keep handlers snapshot-only, with no GPU calls, scheduler locks held during generation, network access, or per-probe allocation of an inference resource.

## 3. Implement the HTTP contract

| Route | Ready response | Other lifecycle states |
| --- | --- | --- |
| `GET /health/live` | HTTP 200 and `{"status":"live"}` | Same response whenever the process can serve HTTP. |
| `GET /health/ready` | HTTP 200 and `{"status":"ready"}` | HTTP 503 and `{"status":"not_ready"}`. |
| `GET /v1/models` | HTTP 200 and a list envelope with one public model | HTTP 503 and the shared `model_not_ready` error envelope. |

The model entry exposes the documented `id`, `object`, `created`, and `owned_by` fields. Use a registration timestamp in Unix seconds that stays stable across requests. Do not expose device metadata, local paths, checkpoint credentials, or startup errors in the public payload. A different alias appears after restarting with a different configured model.

## 4. Build and verify the parallel slice

1. Implement the routes and test transition logic using an injected status source. Add exact response assertions and a regression check that the alias used by discovery is available to the future completions handler.
2. Add a test-only lifespan fixture with a blocking fake initializer and fake worker controlled by events. Use a real ASGI test client and explicitly enter lifespan for lifecycle tests. With an asynchronous HTTPX transport, startup and shutdown need their own lifespan management. See [FastAPI async test guidance](https://fastapi.tiangolo.com/advanced/async-tests/).
3. Keep the API implementation reviewable on its own branch while the scheduler is unfinished. Record final integration as pending until a branch including IL-003 and IL-007 can start a real worker. Keep test-only readiness overrides out of the public server entry point.
4. On the combined build, start with a pinned profile and verify readiness and discovery from a local HTTP client. Repeat with the other profile or a simulated worker failure as appropriate. Confirm the endpoint returns the runtime's alias and that scheduler saturation alone leaves readiness intact.

## Test matrix

| Scenario | Expected evidence |
| --- | --- |
| Model load held open | Liveness returns 200 and readiness and discovery return 503 before the test releases the fake loader. |
| Backend loaded and worker available | Readiness returns 200 and discovery returns the exact one-model JSON shape. Repeated requests preserve the alias and registration time. |
| Backend loaded and worker unavailable | Readiness and discovery remain 503. A later availability transition can publish the ready snapshot. |
| Load or worker failure | Liveness remains 200, readiness returns 503, and public errors exclude raw exceptions, paths, and secrets. |
| Generation active and queue full | Hold fake inference with an event and assert probes complete before releasing it. Keep readiness 200 under saturation while the worker remains healthy. |
| Shutdown during startup or after readiness | Publish stopping, suppress late readiness, and assert resource cleanup occurs once. |
| Configuration and isolation | Validate bind settings and safe defaults. Test independent application instances with different aliases and ensure no model or hardware libraries are needed for route tests. |

Use synchronization events and bounded test waits for concurrency checks. Keep exact response schema assertions separate from timing assertions. Record both deterministic test results and integration evidence. IL-005 and IL-006 retain verification of OpenAI SDK calls for completions.

## Ownership and handoff

Own API application and lifecycle code, route tests, and updates to the public HTTP draft and quickstart for endpoints that actually work. Coordinate shared `pyproject.toml` dependency-group changes with the runtime agent. Keep changes to protocol types in a coordinated contract revision.

Ask IL-003 for the backend factory and the public alias rules. Agree with IL-007 on when a worker reports available, unavailable, and stopping, and which component closes the backend. Share the app factory and snapshot access with IL-005 and the startup command and response examples with measurement. Record what passed with fakes and what passed against the real runtime and worker before marking the story done.
