# 0008 — Schedule sequences at forward boundaries

**Status** Implemented for IL-015. Extends [0004](0004-bounded-inference-scheduler.md) and [0006](0006-benchmark-export.md).

## Context

A FIFO worker driving a whole generation leaves short requests waiting behind long responses. The scheduler must retain per-request deadlines, usage, streaming and disconnect behavior while sharing one device.

## Decision

Keep serial generation as the default. A fixed cohort closes after a window or at capacity. Continuous mode admits new work between forwards. Run one decode per writable sequence, then one bounded, left-padded prefill pass. Divide the token budget between pending prompts and rotate when the budget cannot cover one token per row. Keep the passes separate so padding for long prompts never expands a decode step.

The runtime reserves dense per-layer KV slots and writes only new positions. Logical positions and masks are per row. A slot's old tail is inaccessible after release. Only the worker recycles slots. A full output buffer pauses its sequence and waking the worker after a drain happens outside the buffer lock. A failed forward invalidates its participating rows. Unrelated sequences continue. A failed release stops the worker.

The optional benchmark server counters use an isolated host and a measurement-only interval. Keep client timings, HTTP outcomes and successful token usage independent. The live lab and CLI use the same snapshot.

## Alternatives

A batch-wide generation call prevents mid-generation refill. Per-request workers duplicate device dispatch and complicate ownership. Paged attention and shared-prefix caches require additional allocation and isolation policies. Dense slots make memory cost predictable on the pinned 2,048-token profiles.

## Consequences

Memory scales with capacity times context, even at low occupancy. Noncontiguous active slots require gathering live prefixes. A forward can delay cancellation until its next boundary. Serial supports a wider range of checkpoints. Test precision-sensitive outputs against float32 before attributing divergence to scheduling.

The scheduling model draws on [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) and the chunked-prefill experiments in [Sarathi-Serve](https://www.usenix.org/conference/osdi24/presentation/agrawal).
