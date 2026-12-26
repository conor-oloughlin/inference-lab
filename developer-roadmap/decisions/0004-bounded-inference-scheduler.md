# 0004 — Use one inference worker with bounded waiting and results

Status — Implemented in IL-007. [0008](0008-iteration-scheduling.md) extends the single-slot design for opt-in batching.

## Context

One configured model serves each local process. Tokenization, generation, and iterator cleanup can block, while health and discovery need to respond even at capacity.

## Decision

Reserve one active slot and admit up to the configured number of waiting requests in FIFO order. Use a dedicated thread to tokenize prompts and drive the backend iterator. Bound the delta buffer for each handle and signal terminal outcomes separately, so cancellation can release a producer waiting on a full buffer. Keep the active slot reserved until the iterator unwinds. The worker owns backend teardown.

Put queue and token limits on the server command. The same checkpoint profile can be reused across different request loads. Validate the requested output budget before tokenizing and use the actual prepared tokens and effective model context window for the remaining checks.

## Alternatives

A general-purpose executor would still need explicit admission and result bounds. An unbounded queue would allow waiting work to grow under load. Model-profile limits would couple serving capacity to checkpoint selection.

## Consequences

The API can reject overload immediately and continue serving probes during inference. A slow consumer applies backpressure to the single worker. Cancellation wakes the result producer, and model execution retains its slot while it reaches a supported stopping point. See the [serving interfaces](../contracts/serving.md) and the [server quickstart](../../docs/getting-started.md).
