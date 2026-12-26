# IL-015 — Fixed and continuous batching

The implementation is on `feature/il-015-continuous-batching`, based on `2cd1ede`. See [decision 0008](../decisions/0008-iteration-scheduling.md) for scheduling and cache ownership and the [quickstart](../../docs/getting-started.md#choose-a-scheduler) for launch options.

Serial remains the default. The fixed and continuous policies share the step backend for full-attention Llama and Qwen2 using SDPA. The worker owns dense KV slots, handles cancellation between forwards and pauses streams independently. The lab and benchmark CLI expose scheduler settings and utilization.

## Local verification

- The shared checkout passed 152 Python tests including the local stress-test additions. Coverage includes deadlines, admission, prefill and decode cancellation, backpressure, early termination, failed forwards, slot reuse and HTTP limits.
- Both [CPU cache checks](../../tests/cache_parity.py) matched full-prefix greedy predictions with mixed lengths, reordered slots and recycled storage.
- The [real-model HTTP check](../../tests/real_batch_smoke.py) passed on an Apple M2 Max with PyTorch 2.14.1 and Transformers 4.57.6. SmolLM2-135M and Qwen2.5-0.5B each ran on CPU float32 and MPS float16. All three policies agreed on choices and usage for the four test prompts. Each configuration also completed eight measured streams. In continuous mode a short request finished during a longer stream and disconnecting the stream released capacity.
- The launcher ran SmolLM2 on MPS with four continuous slots. The stress test, four [workloads](../../docs/benchmarks.md) and warm-ups completed 72 requests with no failures. The queue, active sequence count and valid KV token count returned to zero. All four exports passed the browser import parser.
- All 12 frontend unit tests, the TypeScript check, production build and three Playwright tests passed locally.

## Remaining work

Review, hosted CI and merge are pending. CUDA is unverified. The checks above establish correctness on the exercised inputs. Measure speedups and latency tradeoffs separately with repeated matched runs before publishing results. Floating-point rounding can affect greedy choices across batch shapes. Rerun the real-model check with `--float32` to investigate differences.
