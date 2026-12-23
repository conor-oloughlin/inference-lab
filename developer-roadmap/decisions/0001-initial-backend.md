# 0001 — Start with PyTorch

Status: Proposed

## Context

Development starts on an Apple Silicon Mac, while the longer-term goal includes NVIDIA and cloud environments.

## Decision

Use PyTorch for the initial inference backend, targeting MPS on Apple Silicon. Keep backend-specific execution behind an interface.

## Alternatives

A platform-specific runtime or an existing serving engine could be integrated first. Either could reduce some implementation work, with different portability and learning tradeoffs.

## Consequences

The initial implementation can explore scheduling and model execution directly. Hardware behavior and supported operations will still need testing on each target. A future cloud backend may use a dedicated serving engine.
