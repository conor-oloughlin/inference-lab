# IL-003 handoff — Model execution

[Story](../stories.md#il-003-run-a-model-on-mps-or-cpu) · [Implementation plan](../plans/il-003-model-execution.md) · [Model profile reference](../../docs/model-configuration.md)

## Implementation

- `inference_lab.runtime.load_backend(config: ModelConfig) -> Backend` is the synchronous startup factory. It initializes one PyTorch causal model, verifies the effective device and precision through model parameters, and returns `ModelInfo` only after initialization succeeds.
- The public alias comes from `model.alias`, the Hub repository ID, or the neutral `local-model` fallback. The runtime reports the resolved Hub commit and the effective context limit. A local checkpoint reports no revision.
- `prepare` returns the same unpadded, untruncated token IDs that generation uses. The generation iterator publishes cumulative output token counts and confirms them against the returned suffix from Transformers. A generated EOS counts toward usage and terminates with `stop`.
- The producer thread checks cancellation between generation steps and while blocked by the bounded result buffer. On abandonment, close the iterator to signal cancellation and join its producer. Active inference can finish the current model operation before stopping. The final success event is emitted after the producer has joined and the model slot has been released.
- No changes to shared contract types. Runtime packages are opt-in through `requirements/runtime.txt`.

## Verification

- All 43 deterministic tests pass with `PYTHONPATH=src python3 -m unittest discover -s tests`. Runtime tests cover configuration normalization, snapshot use, safe model loading, ordering, cumulative counts, buffered Unicode, EOS and length, and cancellation or errors before and after output.
- Both pinned reference profiles generated non-empty completions on arm64 CPU with PyTorch 2.6.0 and Transformers 4.57.6. The same short prompt used 5 prompt tokens and generated 12 tokens at float32 with finish reason `length` on both profiles.
- A local checkpoint smoke used the pinned SmolLM2 snapshot from disk and confirmed its output text and token usage against an independent tokenizer and Transformers generation call.
- MPS is built into the installed PyTorch, but the execution environment reports that the device is unavailable. The runtime returned its expected device error. Real model generation on an MPS-enabled host remains to be verified.

```bash
python -m inference_lab.smoke configs/smollm2-135m.toml --device cpu --max-tokens 12 --json
python -m inference_lab.smoke configs/qwen2.5-0.5b.toml --device cpu --max-tokens 12 --json
```

## Next handoffs

- **IL-004** can use the synchronous factory behind its existing initializer boundary. Use `ModelInfo.alias` for discovery. Allow a model to load before making the worker available for requests.
- **IL-007 and IL-008** own the active slot and context admission. Check `PreparedPrompt.prompt_tokens` against `ModelInfo.context_window` and the requested generation budget. Pass in a cancellation event, close an abandoned iterator, and wait for it to unwind before running the next request.
