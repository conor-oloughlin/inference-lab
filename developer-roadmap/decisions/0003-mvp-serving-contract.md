# 0003 — Use a small text completions contract

Status — Proposed

## Context

The MVP needs a simple local interface for generation, streaming, and benchmarks. API, scheduler, runtime, and benchmark work are being developed in parallel.

## Decision

Use a subset of the legacy text Completions contract to support OpenAI Python SDK clients. Share the JSON response shape across streamed and non-streamed requests, and offer optional usage totals at the end of a successful stream. Define separate backend events and scheduler handles inside the server so HTTP compatibility does not dictate execution or cancellation.

## Alternatives

A custom HTTP contract would be simpler to change while the server is under construction but would require client adapters. A chat-oriented API would need additional model-specific template behavior before integration tests could exercise real models.

## Consequences

The benchmark runner can obtain server-reported usage from JSON and SSE, and all agents can work from the same fixtures. The MVP still needs real server integration tests for the supported OpenAI Python SDK calls. See the [HTTP draft](../../docs/api-contract.md) and [serving interfaces](../contracts/serving.md).
