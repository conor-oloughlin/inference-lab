# MVP workstreams

Use one agent per workstream when working in parallel. Each [story](stories.md) has one primary workstream. Use the [pickup guide](workstream-pickup.md) for a new chat and record claims and handoffs in [progress](progress.md).

| Tag | Workstream | Owned areas | Stories |
| --- | --- | --- | --- |
| `runtime` | Model configuration and inference | Configuration schema and example model profiles, backend interface implementation, PyTorch execution, model and device tests | IL-001, IL-003 |
| `api` | HTTP API and integration | Shared contract draft, project scaffold and server entry point, HTTP handlers and contract tests, CI configuration, public quickstart | IL-002, IL-004, IL-005, IL-006, IL-012, IL-013 |
| `scheduler` | Scheduling and reliability | Worker, queue and admission policy, deadlines, cancellation, scheduler tests | IL-007, IL-008 |
| `measurement` | Metrics and benchmarking | Metric definitions and recorder, benchmark CLI and workload fixtures, exported run format, baseline report, browser lab and comparison tests | IL-009, IL-010, IL-011, IL-014 |

Ownership applies to review and coordination. If a change crosses a boundary, agree on it with the owning agent before editing the same files. The API agent owns application wiring. The scheduler and API agents own adding metric calls in their components, using the recorder defined by the measurement agent.

## Parallel build sequence

1. **Agree on shared contracts.** The API agent leads [IL-002](stories.md#il-002-agree-on-serving-contracts). Runtime can draft model configuration in parallel. Scheduler can write scenarios for queue behavior, and measurement can draft the benchmark workload and metric definitions. Review the interfaces together before merging code that depends on them.
2. **Build against fakes.** Once the contracts are available, run the four workstreams in parallel. API tests use a fake scheduler. Scheduler tests use a deterministic fake inference backend. Runtime tests use local fixtures and real checkpoints for smoke checks. The benchmark CLI uses an HTTP fixture that implements the agreed response and stream formats.
3. **Connect the real paths.** Wire the HTTP API to the scheduler and runtime and connect metric calls. Run shared contract and failure-path tests. Verify streaming and cancellation together, since disconnect handling spans the API, scheduler, and backend.
4. **Verify the release.** Run the M2 Max and CPU smoke checks, switch between the two example checkpoints, and record single-client and concurrent baseline runs. Review the quickstart against the [MVP exit criteria](releases.md#mvp--serve-and-measure-a-model-locally).

## Handoffs

- **Runtime to scheduler and API.** Provide the loaded model identity, device and precision, token accounting, and supported cancellation behavior.
- **Scheduler to API.** Provide the submission and cancellation interface and the outcomes the HTTP layer needs to report, including overload, timeout, and backend failure.
- **API to measurement.** Provide the completion schema, streaming events, outcome mapping, and a startup command that can be used against a fake or real backend.
- **Measurement to API and scheduler.** Provide metric names, event definitions, and recorder calls. Each component owns reporting the events it can observe directly.

In the [stories](stories.md), **Contract** dependencies unblock implementation with fakes. **Integration** dependencies identify what must be available for final verification. When stories share a verification step, run it jointly once both changes are ready. Send a handoff with the story ID, changed interfaces, verification performed, and remaining work. Record decisions that change public behavior or component boundaries in [decision records](decisions/README.md).

For IL-014, measurement owns the lab and its data needs. API owns mounting the built assets and wiring the aggregate metrics route. Coordinate their contract before connecting the frontend.
