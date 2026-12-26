# Requirements

Inference Lab serves configurable open-weight language models and measures how serving choices affect performance. The first release targets a local server on Apple Silicon with a browser performance lab. Full v1 adds verified NVIDIA support, a cloud deployment path, and comparisons across hardware and batching settings.

The release column indicates when each requirement first applies. All items are planned. See the [release roadmap](releases.md) for milestones and exit criteria.

## Functional requirements

| ID | Requirement | Release | Acceptance evidence |
| --- | --- | --- | --- |
| R1 | Select one supported causal language model per server instance using configuration. Accept either a Hugging Face model ID with an optional revision or a local checkpoint path. | MVP | Start the server with two small publicly accessible, compatible checkpoints in separate runs. Verify discovery reports which model is loaded. Invalid or incompatible configurations fail with a useful error. |
| R2 | Serve text generation over HTTP with JSON and Server-Sent Events. Support a small documented completions API subset and expose the loaded model through a discovery endpoint. | MVP | Contract tests verify request validation, response schemas, stream ordering, normal termination, and handling of an unknown model alias. An OpenAI Python SDK compatibility test exercises both completion modes. |
| R3 | Enforce prompt and output token limits, queue capacity, and request deadlines. Reject overload predictably and clean up work on disconnect where the backend can stop it. | MVP | Fill the queue, expire a waiting request, and disconnect a streaming client. Verify explicit rejection, eventual capacity recovery, and successful service for the next request. |
| R4 | Expose liveness, readiness, and aggregate serving metrics. Record request outcomes, queue depth and wait, latency, and generated tokens. | MVP | Readiness succeeds only after the configured model loads. Tests observe metric changes after successful, rejected, and failed requests. |
| R5 | Run a repeatable benchmark from the CLI against a serving endpoint. Support a fixed workload, configurable concurrency, and export of results and run metadata. | MVP | Run the same workload at two concurrency levels. Export request throughput, output token throughput, latency percentiles, time to first streamed content, and outcome counts. |
| R6 | Select a supported execution device through configuration. Support native macOS MPS and a CPU profile for MVP, then CUDA on Linux and on Windows through WSL 2 in v1. | MVP and v1 | Run the same public API smoke suite against each documented device profile. An explicitly selected unavailable device produces an actionable startup error. |
| R7 | Offer opt-in fixed and continuous batching for JSON and streaming requests, with configurable capacity, fixed dispatch window and continuous prefill budget. | v1 | Tests cover size and window dispatch, mixed lengths, cache reuse, independent cancellation, backpressure and correct response association. Benchmarks compare batching enabled with batch size one. |
| R8 | Provide a browser-based performance lab that shows local server metrics and compares saved benchmark runs. Extend v1 comparisons to cover the verified NVIDIA profiles and batching settings. | MVP and v1 | Load two exports from the same workload and compare throughput, latency, and outcomes side by side. Show which run settings differ and flag missing measurements. |
| R9 | Package the server for a single NVIDIA GPU on a Linux cloud host, with a pinned model revision, configurable storage for model artifacts, and deployment instructions. | v1 | Follow the runbook on a cloud GPU host. Generate text through the deployed endpoint, verify readiness and metrics, and export a benchmark run. |

## Non-functional requirements

| ID | Requirement | Release | Verification |
| --- | --- | --- | --- |
| NFR1 | **Responsiveness.** Keep blocking model execution off the HTTP event loop. Keep health and metrics endpoints responsive while generation is active. | MVP | Hold a fake generation open and confirm health and metrics still respond without waiting for it to finish. |
| NFR2 | **Reliability.** Isolate request failures, release resources when work finishes or is cancelled, and bound queued work and per-request token budgets. | MVP | Test model errors, overload, deadlines, and disconnects. Verify queue and worker capacity recover. |
| NFR3 | **Privacy and safe defaults.** Bind to loopback by default. Omit prompt and completion text from logs and metrics. Keep model execution restricted to operator-configured checkpoints and disable repository-supplied code by default. | MVP | Verify the default configuration and inspect logs and metrics produced by requests with known prompt text. |
| NFR4 | **Testability.** Run API, configuration, scheduler, and failure-path tests in CPU-only CI using a deterministic fake backend. Keep model and device checks separate. | MVP | CI passes without model downloads or a GPU. A documented smoke command exercises real inference on supported hardware. |
| NFR5 | **Reproducibility.** Record model and revision, hardware, backend, precision, workload and generation settings, warm-up and measurement windows, and software versions where available. | MVP | A reviewer can rerun the checked-in workload and identify which conditions differed between runs. |
| NFR6 | **Maintainability.** Keep HTTP handling, scheduling, and inference execution separate. Preserve the API contract across device profiles. | MVP | Contract tests exercise a fake backend and the real-backend smoke suite uses the same public API. |
| NFR7 | **Performance characterization.** Establish a baseline, then measure how load and batching affect throughput, tail latency, and rejection rates. Document the tested hardware and settings alongside any performance claim. | v1 | Publish repeat runs with controlled model, prompts, and generation settings. Document tradeoffs and saturation points observed on the test hardware. |
| NFR8 | **Hosted access.** For a network-accessible deployment, use HTTPS and authenticated, rate-limited access. Restrict operational endpoints such as metrics to authorized operators. | v1 | Verify authorized requests succeed and unauthorized requests cannot invoke inference or retrieve metrics. |
| NFR9 | **Usability.** Document installation, configuration, generation, and benchmark workflows for each supported platform. Explain model compatibility, access requirements, and hardware constraints. | MVP and v1 | Follow the quickstart on MVP hardware and the platform guides on each v1 target. Record which hardware was verified. |

Performance targets are workload- and hardware-specific. Set numerical goals after measuring the MVP baseline. Report client-observed stream timing separately from server-side token timing, since one streamed chunk can contain several tokens.
