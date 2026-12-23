# IL-003 implementation plan — Run a model on MPS or CPU

**Review status** Approved · **Workstream** `runtime` · **Suggested branch** `feat/il-003-model-execution`

Implement the first real inference backend. A developer can choose a checkpoint and device through a model profile, generate text from a local smoke command, and inspect the actual model identity, device, precision, and token usage.

[User story and acceptance criteria](../stories.md#il-003-run-a-model-on-mps-or-cpu) · [Requirements](../requirements.md) · [Current handoffs](../progress.md)

## Starting point and boundaries

- Build from a base containing IL-001 and IL-002. Those changes were merged in [PR #2](https://github.com/conor-oloughlin/inference-lab/pull/2) and [PR #1](https://github.com/conor-oloughlin/inference-lab/pull/1). Use the merged contract as the implementation base.
- Use `load_config`, `ModelConfig`, and the existing typed checkpoint sources. Implement `Backend`, `ModelInfo`, `PreparedPrompt`, and generation events from the IL-002 contract. Let the scheduler own admission, request deadlines, and serialization of work.
- Support a single decoder-only causal model on one explicitly selected device. The first generation path takes raw prompts and uses greedy decoding. HTTP serving, chat templates, sampling controls, batching, CUDA, and hot reload are outside this story.

## 1. Extend the model profile

Keep existing profiles valid. Validate and normalize operator input once at the TOML boundary and pass typed settings onward.

| Setting | Proposed behavior |
| --- | --- |
| `model.id` or `model.path` | Preserve the existing mutually exclusive sources. Resolve local relative paths from the profile directory. |
| `model.revision` | Preserve the optional Hub revision. Pin a full commit in both reference profiles. |
| `model.device` | Preserve explicit `cpu` or `mps`. Use one shared device type. Introduce a string enum if it replaces repeated parsing and preserves the accepted TOML values. |
| `model.alias` | Optional public identifier. Default to the Hub repository ID for a remote model and a neutral `local-model` for a local checkpoint. Give each reference profile a distinct alias. Never derive the public alias from a local path. |
| `model.precision` | Use a small enum for `auto`, `float32`, and `float16`. Start with CPU float32 and MPS float16 for `auto`, subject to smoke results. Map policy to backend dtypes in one place and reject unsupported device and precision combinations with a corrective message. |
| `model.max_context_tokens` | Optional positive operator cap. The effective limit is the smaller of this cap and the verified model limit. A cap cannot increase the model's supported context. |
| `model.trust_remote_code` | Preserve the existing locked-off setting and pass it to every loader that accepts it. |

Use enum members for closed choices, typed values for settings, and a named constant when a default is shared. Keep free-form identifiers, prompts, and paths as data. Document the defaults where the profile is explained.

## 2. Load the checkpoint and report effective settings

1. Add a synchronous factory such as `load_backend(config: ModelConfig) -> Backend` in a runtime-owned module. Keep heavy imports out of the package root, shared contracts, and configuration parser. Keep runtime dependencies in a separate requirements file and record the tested versions.
2. Validate MPS availability before downloading or loading weights. An explicit unavailable device should fail with a clear explanation and a CPU option to try. Keep device and precision selection explicit and report the observed device and dtype from the loaded model. See [PyTorch's MPS backend documentation](https://docs.pytorch.org/docs/2.16/notes/mps.html).
3. Resolve a Hub source to one immutable snapshot for both the model and tokenizer. Use the requested revision or resolve the default reference once, then record the actual commit in `ModelInfo.revision`. Reuse the model cache and limit downloads to the model, tokenizer, and configuration artifacts needed by the loaders. For a local source, validate the directory and use local loading. Leave the revision unset when it is unknown.
4. Load using Transformers causal model and tokenizer loaders with repository-supplied code disabled. Use safetensors for weights, place the model on the selected device, and use evaluation and inference modes. Handle unsupported architectures, missing artifacts, and unavailable devices with actionable startup errors. Keep checkpoint paths and loader exceptions out of client-facing errors.
5. Determine the context window using finite, credible model and tokenizer metadata. Treat sentinel tokenizer limits as unset. Reject a checkpoint with no reliable context limit for the supported architecture. Publish `ModelInfo` only after initialization succeeds. Make `close()` safe after normal shutdown and partial initialization, and keep it separate from per-request cleanup.

## 3. Implement preparation and generation

- `prepare(prompt)` tokenizes the raw prompt without truncation or padding and includes any special tokens that are actually passed to the model. Return the IDs in `PreparedPrompt`. The scheduler uses the exact count to enforce request and context limits.
- `generate(prepared, max_tokens, cancelled)` keeps tensors on the selected device, uses one sequence and a hard `max_new_tokens` cap, and leaves cache handling to Transformers. Keep generation defaults in one place and avoid mutating shared model configuration per request.
- Prove incremental output with a small spike using `generate`, the Transformers streamer interface, and an event-backed stopping criterion. Prefer the library's text buffering for partial words and Unicode. Add only the adapter needed to observe generated token IDs and finish status. See the [Transformers generation utilities](https://huggingface.co/docs/transformers/en/internal/generation_utils).
- If the streamer needs a producer thread, bound its handoff to the iterator, propagate producer exceptions to the consumer, and make writes cancellation-aware. Handle iterator close and consumer abandonment with a shared signal and join the producer before releasing model ownership. Add tests for cancellation while a slow consumer has filled the handoff. Maintain one active model call per worker.
- Count actual generated model IDs, including a generated EOS token, and exclude prompt IDs. `TextDelta.completion_tokens` is cumulative even when text is buffered. Verify final usage against the generated sequence suffix. Emit exactly one `GenerationFinished` on success with `stop` for EOS and `length` when the budget is reached without EOS. A cancelled or failed request emits no success event.
- Check cancellation before starting and between supported generation steps. An in-flight model operation runs until it returns. The iterator only releases the active worker after generation has unwound. Use the existing `Failure` and `GenerationError` types for stable failure reporting, and coordinate any contract changes before implementing them.

## 4. Package the profiles and smoke command

| Reference checkpoint | Revision proposed for verification |
| --- | --- |
| [SmolLM2-135M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct) | [`12fd25f77366fa6b3b4b768ec3050bf629380bac`](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/tree/12fd25f77366fa6b3b4b768ec3050bf629380bac) |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | [`7ae557604adf67be50417f59c2c2f167def9a775`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/commit/7ae557604adf67be50417f59c2c2f167def9a775) |

Both are candidate public checkpoints with safetensors weights. Keep the profiles and the tested model instructions in the repo. Keep downloaded artifacts in a local cache. Add a reproducible smoke entry point that reads a profile, takes a short prompt and token budget, prints the generated text and usage, and exits cleanly. Document how to switch checkpoints by restarting with a different profile and how to set `device = "cpu"`.

## Verification and completion

| Check | Evidence to record |
| --- | --- |
| Configuration and loading | Deterministic tests for old profiles, aliases, context caps, precision parsing, early unavailable-device errors, pass-through of loader settings, and resolving the same revision for both loaders. |
| Generation and accounting | Fixture tests for first text before finish, cumulative totals, Unicode or buffered text, token budget, EOS at the limit, and zero output before an early error. Verify prompt IDs and generated suffix counts with a real tokenizer and model. |
| Cancellation and cleanup | Test cancellation before execution and during generation, abandoned iterators, a full result handoff, and a producer exception. Verify release and that the next request can generate. Test close after shutdown and absence of prompt or completion text in error logs. |
| Real hardware | Run SmolLM2 on CPU and MPS and Qwen on MPS. Record the actual model revision, PyTorch and Transformers versions, device, precision, finish reason, and usage. Run a local-checkpoint smoke from a cached fixture or snapshot if possible. Assert valid non-empty output on an appropriate prompt and internally consistent usage. Exact generated text may differ by device. |
| Routine checks | Keep `PYTHONPATH=src python3 -m unittest discover -s tests` independent of GPUs and downloads. Run real-model checks explicitly and track any platform that could not be verified. |

## Ownership and handoff

Own the model parser extensions, runtime module, model profiles, runtime tests, and model usage guide. Both agents may need `pyproject.toml`. Coordinate separate dependency groups and reconcile packaging in integration. Keep operational choices in the profile and document the resulting schema and supported combinations.

Hand IL-004 the factory signature and alias precedence. Hand IL-007 the context limit, token counts, and cancellation guarantees. Record the command, dependency versions, verified devices, and any contract changes in the handoff. Completion requires both pinned profiles and the real CPU and MPS evidence in the story.
