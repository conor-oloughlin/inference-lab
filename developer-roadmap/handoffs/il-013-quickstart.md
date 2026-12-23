# IL-013 · Local quickstart verification

[Story](../stories.md#il-013-follow-the-local-quickstart-end-to-end) ·
[Getting started](../../docs/getting-started.md) ·
[M2 Max baseline](../../docs/baselines/m2-max-smollm2-135m.md)

Branch `feature/il-013-quickstart` includes the setup script and launcher. The
launcher selects SmolLM2 on MPS on Apple Silicon and CPU elsewhere by default.
An explicit profile supplies its own device, and `--device` overrides it for
the current run. The frontend build is optional and shares the API's origin.

## Tested environment

Apple M2 Max with 32 GB unified memory, macOS 14.6.1 (23G93), arm64 Python
3.11.5, Node.js 24.24.0, PyTorch 2.14.1, Transformers 4.57.6, FastAPI 0.168.4,
Uvicorn 0.58.0, OpenAI SDK 2.54.0, and local Google Chrome. The MPS runs used
float16. The CPU runs used float32. Linux, WSL, and newer macOS versions were
outside this run's hardware and OS coverage.

| Model | Hub revision | Quickstart verification |
| --- | --- | --- |
| `HuggingFaceTB/SmolLM2-135M-Instruct` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | MPS JSON and SSE through curl and the SDK, live metrics, both benchmark exports, CPU smoke and HTTP completion |
| `Qwen/Qwen2.5-0.5B-Instruct` | `7ae557604adf67be50417f59c2c2f167def9a775` | MPS discovery and SDK streaming after restarting on the same port with the Qwen profile |

The scripts were verified from a fresh `.venv` and a clean npm install. Both
pinned checkpoints were fetched into a temporary cache and serving was repeated
in offline mode. `./scripts/setup.sh --server-only` passed with Node.js absent
from `PATH`, followed by a real CPU smoke and a CPU HTTP completion. On macOS
14.6.1, PyTorch 2.16.0 failed in a Metal kernel compiled for Metal 3.2 and
2.15.0 aborted on an unavailable MPS API. The runtime requirements cap PyTorch
below 2.15 on Apple Silicon macOS 14. The fresh setup resolved 2.14.1.

## MVP exit criteria

| Criterion | Evidence |
| --- | --- |
| M2 Max quickstart, model switch, and CPU smoke | Both aliases appeared in discovery on their respective starts. SmolLM2 and Qwen returned non-empty streamed output on MPS. The CPU smoke returned 16 generated tokens and non-empty output. |
| Deterministic reliability checks | All 127 Python tests passed, including invalid configuration and requests, streaming, queue limits, deadlines, disconnects, and recovery from backend errors. |
| Single-client and concurrent benchmarks | Both documented commands produced schema-v1 exports with two successful warm-ups and 16 successful measured requests, all with final usage, and zero unsuccessful requests. The published baseline links its original exports and records hardware, revision, settings, latency, throughput, and outcomes. |
| Live metrics and browser comparison | Chrome showed the live success counter advance from 0 to 40 and compared both newly generated exports and the original baseline. It marked the concurrency change and showed unavailable device metadata for the new runs. All 9 frontend unit tests and 2 Playwright smoke tests passed. |

The deployment scope is local loopback with one model and one worker per
server. SDK compatibility covers legacy text completions. See the
[serving contract](../../docs/api-contract.md) for the supported fields and
the [release roadmap](../releases.md) for later platform targets.
