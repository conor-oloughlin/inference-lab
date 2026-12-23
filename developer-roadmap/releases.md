# Release roadmap

## MVP — Serve and measure a model locally

A developer can start Inference Lab on an Apple Silicon Mac, select a supported model through configuration, stream a completion, and run a repeatable benchmark. CPU mode keeps the same workflow available for smoke tests and development.

### Features

- **Model configuration.** Load one checkpoint per process at startup. Supply profiles for two small publicly accessible checkpoints and instructions for switching between them. Report the selected model and device at startup.
- **Serving API.** Support model discovery, JSON completions, streaming completions, liveness, and readiness. Document the supported request fields and error responses. Verify JSON and streaming completions with the OpenAI Python SDK.
- **Request scheduling.** Start with one inference worker and a bounded queue. Enforce generation limits and deadlines. Remove cancelled queued work and stop active generation at the next point the backend supports.
- **Observability.** Expose metrics for outcomes, request latency, queue depth and wait, and generated tokens.
- **Benchmark CLI.** Run a checked-in workload at configurable concurrency, separate warm-up from measurement, and export run metadata and results. Use the CLI and metrics endpoint for inspection during MVP.

### Build order

See [MVP workstreams](workstreams.md) for work that can proceed in parallel and what must come together for release verification.

1. **Configuration and execution.** Define the validated model profile and execution interface. Verify real generation on MPS and CPU.
2. **Serving and reliability.** Add the HTTP contract, streaming, queue, and cancellation behavior. Run deterministic tests in CI.
3. **Metrics and benchmarks.** Instrument the request lifecycle and publish an initial local benchmark with a reproducible quickstart.

### Exit criteria

- The quickstart works end to end on the M2 Max, including a model switch and streamed output. The CPU profile passes a real-model smoke test.
- Automated tests cover invalid configuration, invalid requests, streaming, queue saturation, deadlines, disconnects, and recovery from a backend error.
- The benchmark CLI produces a baseline at single-client and concurrent load. The report includes the model revision, hardware, settings, latency, throughput, and unsuccessful request counts.

## Full v1 — Compare serving configurations across platforms

A developer can run the same API and benchmark suite on a Mac or an NVIDIA-equipped machine, deploy the server to a cloud GPU host, and use the browser lab to understand performance differences.

### Features beyond the MVP

- **Verified CUDA profiles.** Add tested setup instructions for NVIDIA GPUs on Linux and Windows through WSL 2. Keep the client request format consistent across MPS, CPU, and CUDA.
- **Configurable microbatching.** Group compatible non-streaming requests. Expose batch size and dispatch window and retain a batch-size-one baseline. Continue serving streaming requests without batching in v1.
- **Performance lab.** View server metrics and compare saved runs across models, devices, and scheduling configurations. Surface workload and configuration differences to make comparisons interpretable. Include peak memory where meaningful device measurements are available.
- **Cloud deployment.** Provide a reproducible single-GPU Linux container deployment and runbook for model storage, readiness, access control, and operational checks.
- **Release documentation.** Publish the supported platform matrix, configuration and API references, benchmark instructions, and a case study with measured results.

### Exit criteria

- The documented serving and benchmark workflows pass on Apple Silicon, Windows with NVIDIA through WSL 2, and a Linux NVIDIA cloud host. Record the tested hardware, runtime versions, and model revisions.
- The deployed endpoint returns a streamed completion over HTTPS with authentication and rejects an unauthorized request. The deployment runbook covers configuration, startup, and shutdown.
- The lab displays and compares exported runs. The case study compares batch size one with at least one batching configuration and compares a shared model and workload on Apple Silicon and NVIDIA hardware. Disclose differences such as precision or backend settings.
- Each [requirement](requirements.md) has corresponding verification evidence or a documented change in scope.

## Later work

Continuous batching, vLLM or other execution engines, automatic tuning, request routing across multiple loaded models, and multi-GPU scaling are follow-up candidates. One model per server instance and a single GPU per hosted instance are the v1 scope.
