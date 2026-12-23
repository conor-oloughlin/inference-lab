# MVP user stories

These stories cover the [MVP release](releases.md). Requirement IDs refer to the [requirements](requirements.md). See [workstreams](workstreams.md) for file ownership, dependency types, and handoffs. Track status and assignment in [progress](progress.md).

## IL-001 Select a model through configuration

**Workstream** `runtime` · **Requirements** R1, R6, NFR3 · **Depends on** None

As a developer, I want to choose a model and execution device through configuration so I can switch checkpoints without changing code.

- Configuration accepts exactly one Hugging Face model ID or local checkpoint path, an optional revision for a model ID, and an explicit MPS or CPU device.
- Configuration tests cover both source types, conflicting sources, and invalid device settings. Errors identify the setting and how to correct it.
- The serving path uses the operator-configured checkpoint. Repository-supplied model code is disabled by default.

## IL-002 Agree on serving contracts

**Workstream** `api` · **Requirements** R2, R3, R4, R5, NFR4, NFR6 · **Depends on** None

As a contributor, I want shared interfaces and fixtures so I can build my component while other agents work on theirs.

- Record the smallest agreed HTTP contract for model discovery, completions, streaming, health, and metrics. Include the supported completions request fields, response and stream examples, usage counts, and error mapping.
- Record the internal interfaces for backend startup and generation, scheduler submission and cancellation, readiness, and metric reporting. Define who owns token accounting and resource cleanup.
- Add the minimal package and test structure, a deterministic fake backend, and example request, completion, and failure fixtures. Identify contract changes in handoffs so dependent agents can update together.

## IL-003 Run a model on MPS or CPU

**Workstream** `runtime` · **Requirements** R1, R6, NFR3, NFR6 · **Depends on** IL-001 and the IL-002 contract

As a local developer, I want to run generation on my Mac GPU or CPU so I can use the same serving workflow on either device.

- The backend loads one supported causal language model per instance and reports the model identity, loaded device, and precision.
- Provide example profiles for two small publicly accessible checkpoints. Pin their revisions and document where to obtain them and how to switch.
- Smoke checks generate text on MPS and CPU. An explicitly requested unavailable device fails with a clear message.
- Verify prompt and output token accounting against a real tokenizer. Document where active generation can observe cancellation.

## IL-004 Discover the loaded model and check readiness

**Workstream** `api` · **Requirements** R1, R2, R4, NFR1 · **Depends on** IL-002 contract. Integrate with IL-003 and IL-007.

As an API client, I want to identify the model and check whether it can accept requests before I send a prompt.

- Model discovery lists the single loaded model and uses the same alias accepted by completions.
- Liveness and readiness have documented semantics. Readiness succeeds only after the configured backend has loaded and is available for requests.
- Tests cover the ready and unavailable states and verify health requests complete while fake generation is active.

## IL-005 Request a JSON completion

**Workstream** `api` · **Requirements** R2, R3, NFR3, NFR6 · **Depends on** IL-002 contract. Integrate with IL-007.

As an application developer, I want to call the local server through HTTP or the OpenAI Python SDK so I can integrate it with an existing client.

- A valid request to `POST /v1/completions` returns generated text, the model alias, a finish reason, and token usage in the documented response shape.
- Tests cover invalid fields, an unknown model alias, the scheduler's overload response, and backend failure.
- A compatibility test uses an OpenAI Python SDK client pointed at the local server to make a non-streaming completion with the supported fields.
- The server binds to loopback by default. Request logging and error responses omit raw prompts and generated text.

## IL-006 Stream a completion

**Workstream** `api` · **Requirements** R2, R3, NFR2 · **Depends on** IL-002 contract and IL-005. Integrate with IL-008.

As a client, I want to receive generated text as it becomes available and be able to disconnect when I stop waiting.

- A streaming completion emits ordered Server-Sent Events and a documented terminal event. Tests verify that content can arrive before generation finishes.
- A compatibility test uses the OpenAI Python SDK to consume the streamed text and finish cleanly.
- Define and test how an error is surfaced after streaming has started. A disconnect signals cancellation to the scheduler.

## IL-007 Bound queued work and generation

**Workstream** `scheduler` · **Requirements** R3, NFR1, NFR2, NFR6 · **Depends on** IL-002 contract

As a developer sending concurrent requests, I want predictable admission limits so the server remains responsive when the model is busy.

- Use one inference worker and a bounded waiting queue. Report overload immediately when a request cannot be admitted.
- Enforce prompt and output token budgets, including the configured context limit, without silently truncating a request.
- Keep blocking inference off the HTTP event loop. Fake-backend tests cover simultaneous submissions, queue saturation, token limits, and a request succeeding after capacity frees up.

## IL-008 Cancel and recover from failed requests

**Workstream** `scheduler` · **Requirements** R3, NFR2 · **Depends on** IL-007. Integrate with IL-003 and IL-006.

As a server operator, I want expired, disconnected, and failed requests to release resources so other requests can proceed.

- A request that expires or is cancelled while queued is never executed. A request that expires or disconnects in flight signals the backend to stop at a supported point.
- Active work occupies capacity until inference exits. Success, cancellation, deadline expiry, and backend exceptions each complete cleanup without leaking worker or queue capacity.
- Deterministic tests cover queued and active cancellation, a backend exception, and a successful request after each failure path.

## IL-009 Expose serving metrics

**Workstream** `measurement` · **Requirements** R4, NFR1, NFR3 · **Depends on** IL-002 contract. Integrate with IL-005 through IL-008.

As a developer operating the server, I want aggregate metrics so I can distinguish queue pressure from slow generation.

- Expose request outcomes, request latency, queue depth and wait, and generated token counts through the documented metrics endpoint.
- Verify metric changes for success, overload, cancellation, and backend failure. Verify the endpoint responds while fake generation is active.
- Metric labels contain bounded categories and exclude prompts, completion text, and request IDs.

## IL-010 Run and export a reproducible benchmark

**Workstream** `measurement` · **Requirements** R5, NFR5 · **Depends on** IL-002 HTTP contract. Integrate with IL-006.

As a developer testing serving performance, I want to load a fixed workload and export results so I can repeat a run under comparable conditions.

- The CLI accepts an endpoint, a checked-in workload, and a concurrency setting. It separates warm-up requests from the measured run.
- Results include request and output-token throughput, latency percentiles, time to first non-empty streamed content, and outcome counts. Report token throughput from server usage counts and identify unavailable values explicitly.
- Export model and revision, hardware, device and precision, software versions where available, workload and generation settings, concurrency, and measurement windows. Allow externally supplied metadata for runs against another host.
- Use an HTTP fixture to verify successful, rejected, timed-out, and failed requests are accounted for and stream timing starts from the request.

## IL-011 Record the M2 Max baseline

**Workstream** `measurement` · **Requirements** R5, NFR5 · **Depends on** IL-003, IL-006, IL-009, IL-010

As a reviewer, I want a measured local baseline so I can reproduce the experiment and see what changes under concurrent load.

- Run the same pinned model, workload, and generation settings at concurrency one and at one higher concurrency on the M2 Max.
- Publish the commands, machine and runtime metadata, and reported throughput, latency, and outcomes in a baseline report. Identify the client-side stream timing and server-side measurements.
- Verify the report and exported results agree. Record the test conditions alongside observations about saturation or throughput.

## IL-012 Run deterministic checks in CI

**Workstream** `api` · **Requirements** NFR4, NFR6 · **Depends on** IL-002. Integrate with the workstream test suites.

As a contributor, I want a fast CI check so I can change one component without requiring access to a model or GPU.

- Configure a GitHub Actions workflow and a matching local command for deterministic tests. The routine suite uses a fake backend and runs without GPU access or model downloads.
- Include configuration, HTTP and SDK compatibility, scheduler, metrics, and benchmark fixture tests as they land. Keep real-model smoke checks separately runnable.
- Verify the local CI command before handoff. Verify the hosted workflow when the repository has a remote with Actions enabled.

## IL-013 Follow the local quickstart end to end

**Workstream** `api` · **Requirements** R1, R2, R5, R6, NFR9 · **Depends on** IL-003 through IL-012 for release verification

As a first-time user, I want a quickstart that takes me from installation to my first benchmark without needing project context.

- Document setup for Apple Silicon and CPU, the two model profiles, JSON and streaming examples, the supported SDK calls, and the benchmark commands.
- Follow the guide on the M2 Max, switch models by restarting with the second profile, and verify discovery reflects the change. Run the real-model CPU smoke check.
- Link the baseline and record the tested platform, model revisions, and known API and hardware limitations. Confirm the MVP exit criteria against actual results.
