# Getting started

Inference Lab runs a text completion API and serves the Performance Lab from the same local address. The browser lab shows live server metrics and compares saved benchmarks. Use the terminal to send a prompt or run a benchmark.

## Before you start

- Open a terminal on macOS or Linux. On Windows, use a Linux terminal in WSL for these commands.
- Use a GitHub account with access if the repository requires sign-in. If you use GitHub CLI, `gh auth login` and `gh repo clone conor-oloughlin/inference-lab` can handle authentication and cloning.
- Have Git, Python 3.11 or newer, and Node.js with npm installed. Use Node.js 22.12+ or 20.19+ on the 20.x line. Use native arm64 tools for Apple Silicon acceleration.
- Allow a few minutes for package installation and the first model download. Setup uses the Python and npm package registries. The server fetches the pinned model from Hugging Face Hub on first use and reuses the local cache on subsequent starts. Both example checkpoints are publicly available.

Check your installed tools with `git --version`, `python3 --version`, `node --version`, and `npm --version`.

## Start the local server

In your first terminal, clone the repository, install the dependencies, and start the server. If you already cloned it, open a terminal in that folder and start at `./scripts/setup.sh`.

```sh
git clone https://github.com/conor-oloughlin/inference-lab.git
cd inference-lab
./scripts/setup.sh
./scripts/start.sh
```

Setup creates `.venv` inside the checkout, installs the Python packages, and builds the frontend. Rerun it after pulling changes to dependencies or frontend code. Set `PYTHON=python3.11` before `./scripts/setup.sh` to choose a specific interpreter when creating the environment. For a server-only install, run `./scripts/setup.sh --server-only` to skip Node.js and the browser build.

Leave this terminal running. Open [Performance Lab](http://127.0.0.1:8000/lab) in a browser. The server loads the model in the background. Wait for `Loaded model smollm2-135m` in the terminal before sending requests. Press **Ctrl+C** in the server terminal to stop it.

Open a second terminal in the same project folder for the rest of this guide. Check readiness and confirm the loaded model alias.

```sh
curl -fsS http://127.0.0.1:8000/health/ready
curl -fsS http://127.0.0.1:8000/v1/models
```

Readiness returns `{"status":"ready"}` and discovery lists `smollm2-135m` as the `id`. A 503 means the model or worker is still unavailable. The `/health/live` endpoint reports whether the HTTP process can respond during model startup.

### Choose a model or device

The launcher defaults to the smaller SmolLM2 profile, using MPS on Apple Silicon and CPU on other machines. Stop the running server before using another profile or device. The API and lab share the same address after the restart.

| Profile | Alias | Pinned revision |
| --- | --- | --- |
| [SmolLM2-135M-Instruct](../configs/smollm2-135m.toml) | `smollm2-135m` | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| [Qwen2.5-0.5B-Instruct](../configs/qwen2.5-0.5b.toml) | `qwen2.5-0.5b` | `7ae557604adf67be50417f59c2c2f167def9a775` |

```sh
# Use SmolLM2 on CPU, including on Apple Silicon.
./scripts/start.sh --device cpu

# Switch to Qwen on Apple Silicon. An explicit profile uses its own device setting.
./scripts/start.sh --model-config configs/qwen2.5-0.5b.toml

# Switch to Qwen on CPU.
./scripts/start.sh --model-config configs/qwen2.5-0.5b.toml --device cpu
```

Run one of these commands at a time. Query `/v1/models` again after switching. If you continue with Qwen, replace `smollm2-135m` with `qwen2.5-0.5b` in the completion and benchmark examples. See the [model configuration guide](model-configuration.md) for custom checkpoints.

Run `./scripts/start.sh --help` for the server options. For an HTTP probe-only session, run `.venv/bin/python -m inference_lab.server` directly without a profile.

## Request a completion

After readiness returns HTTP 200, use the alias from model discovery. This example uses the SmolLM2 profile.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m","prompt":"The capital of France is","max_tokens":8}'
```

The response includes the text and finish reason in `choices[0]` and the token counts in `usage`.

## Stream a completion

Set `stream` to `true` to receive text as it becomes available. The `-N` flag tells curl to display each event as it arrives.

```bash
curl -fsSN http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m","prompt":"The capital of France is","max_tokens":8,"stream":true}'
```

The stream ends with `data: [DONE]`. Closing the connection signals cancellation. See the [HTTP API contract](api-contract.md#streaming-completions) for stream termination and error handling.

## Use the Python SDK

The setup script installs the OpenAI Python SDK into `.venv`. Paste this block into your second terminal to run both calls. The `local` key is a placeholder required by the SDK for this loopback server.

```sh
.venv/bin/python - <<'PY'
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local") as client:
    completion = client.completions.create(
        model="smollm2-135m", prompt="The capital of France is", max_tokens=8
    )
    print(completion.choices[0].text)

    with client.completions.create(
        model="smollm2-135m", prompt="The capital of France is", max_tokens=8,
        stream=True, stream_options={"include_usage": True},
    ) as chunks:
        for chunk in chunks:
            if chunk.choices:
                print(chunk.choices[0].text, end="", flush=True)
            if chunk.usage:
                print(f"\n{chunk.usage.completion_tokens} output tokens")
PY
```

The optional usage chunk arrives after the finish chunk and has an empty `choices` list.

## Choose a scheduler

Stop the previous server before changing modes. Both example checkpoints support all three modes on CPU and MPS. The same JSON and SSE clients work in each mode.

```sh
./scripts/start.sh --scheduler continuous --max-batch-size 4 --prefill-chunk-tokens 128
```

| Mode | Dispatch behavior |
| --- | --- |
| `serial` (default) | One generation at a time with Transformers' built-in greedy generator. |
| `fixed` | Wait up to `--batch-window-ms` (default 2) for a group, dispatch early when full and admit the next group once every member finishes. |
| `continuous` | Fill available slots between iterations. Advance ready decoders, then process a bounded chunk of pending prompts. |

Both batching modes reserve up to `--max-batch-size` slots (default 4). Each has its own prompt, output budget, tokenizer state and KV cache. A full response buffer pauses only that sequence. A cancelled slot becomes reusable when its current forward returns. Fixed batches can shrink as sequences finish. Only continuous batches refill mid-generation.

In continuous mode `--prefill-chunk-tokens` bounds the total padded prompt tokens per round. A smaller value shortens individual prefill calls and increases the number of calls needed for long prompts. Larger batches consume more memory. Four SmolLM2 float16 slots at 2,048 tokens reserve 180 MiB for keys and values, excluding weights, temporary tensors and allocator overhead. The lab shows occupied slots and valid KV tokens.

Batch mode currently requires a full-attention Llama or Qwen2 checkpoint using PyTorch SDPA. Use serial mode for other architectures. Greedy tokens can differ across batch shapes when floating-point rounding changes the highest-scoring token.

## Serving limits

| Flag | Default | What it controls |
| --- | --- | --- |
| `--queue-capacity` | 8 | Maximum waiting requests beyond reserved slots. Set to 0 to reject work that would wait for a free slot. |
| `--max-request-bytes` | 1048576 | Maximum completion body size, including JSON and UTF-8 encoding. |
| `--max-prompt-tokens` | 2048 | Positive maximum number of prompt tokens, including special tokens. |
| `--max-output-tokens` | 256 | Positive maximum number of requested new tokens per generation. |

The prompt and requested output together must fit within the model's effective context window. The scheduler rejects requests that exceed its limits and keeps readiness healthy when the queue is full. Each completion has a 120-second deadline that covers waiting and generation. See the [HTTP API contract](api-contract.md) for supported fields and error codes.

## Inspect serving metrics

```sh
curl -fsS http://127.0.0.1:8000/metrics
```

Scrape this endpoint before and after sending completions to see request outcomes, latency, queue depth and wait, and generated tokens. The [metrics reference](api-contract.md#serving-metrics) defines the measurements and units.

## Run a benchmark

With the server ready, run the checked-in workload once with one client and once with up to four simultaneous clients. Paste the block into your second terminal. The benchmark client is included in setup. Use the alias returned by `GET /v1/models`.

```bash
for concurrency in 1 4; do
  .venv/bin/python -m inference_lab.benchmark \
    --endpoint http://127.0.0.1:8000/v1/completions \
    --model smollm2-135m \
    --workload benchmarks/workloads/short-prompts.json \
    --concurrency "$concurrency" \
    --output "benchmark-results/concurrency-$concurrency.json"
done
```

Both runs make two warm-up requests before measuring the same 16 prompts. Each writes a JSON file into `benchmark-results/`. Use `--metadata` to supply the serving host and model revision for reproducible reports. See the [benchmark reference](benchmarks.md) for metadata and export fields.

## Open the Performance Lab

Open [Performance Lab](http://127.0.0.1:8000/lab) while the server is running. **Live metrics** updates automatically. Send a completion or run a benchmark to see activity. If the feed goes stale or disconnects, the lab labels the last recorded values and retries.

In **Compare runs**, choose the concurrency 1 JSON export as the **Reference
run** and the concurrency 4 export as the **Candidate run**. The comparison
shows results from the measured window, marks settings that changed, and labels unavailable values. To try the comparison before running a benchmark, select `concurrency-1.json` and `concurrency-4.json` from `benchmarks/baselines/m2-max-smollm2-135m/` in your checkout. The lab reads files locally in the browser. The [M2 Max baseline report](baselines/m2-max-smollm2-135m.md) explains the measured results and links to the original exports.

## Troubleshooting

| Symptom | What to do |
| --- | --- |
| Setup reports a Node.js version error | Switch to Node.js 22.12+ and rerun `./scripts/setup.sh`. |
| Port 8000 is already in use | Stop the previous server or run `./scripts/start.sh --port 8001`. Use that port in the browser, SDK, and curl commands. |
| `/lab` says the frontend build is missing | Run `./scripts/setup.sh` without `--server-only`, then restart the server from the same checkout. |
| Readiness still returns 503 after startup | Check the server terminal. Run `.venv/bin/python -m inference_lab.smoke configs/smollm2-135m.toml --device cpu` for model-load diagnostics and to verify CPU inference. A cold cache needs Hub access. |
| MPS is unavailable or generation fails on MPS | Rerun setup to install a compatible PyTorch version on macOS 14, or restart with `./scripts/start.sh --device cpu`. Use native arm64 Python and an MPS-enabled PyTorch build for acceleration. |

## MVP scope

Each server loads one model and runs one inference worker. The API supports the legacy text completions subset and assumes local, loopback use without authentication. [SDK compatibility](api-contract.md#sdk-compatibility)

The quickstart was verified on an Apple M2 Max with macOS 14.6.1, using MPS and CPU. The [MVP verification notes](../developer-roadmap/handoffs/il-013-quickstart.md) record the tested package versions and hardware coverage.

## Run deterministic tests

From the repository root, use a clean Python 3.11 virtual environment to match GitHub Actions.

```bash
python -m pip install -e '.[api,api-test,benchmark]'
PYTHONPATH=src python -m unittest discover -s tests -v
```

The suite covers configuration, HTTP and SDK compatibility, scheduling, metrics,
and benchmark fixtures. It uses deterministic fakes and needs no GPU or model
downloads. SDK and disconnect tests use an ephemeral loopback port. To exercise
real inference, run the separate [model smoke command](model-configuration.md#run-a-local-completion).

To check the browser lab, run the full setup and the frontend tests. The
browser smoke check starts FastAPI with a deterministic backend.

```sh
npm --prefix frontend test
(cd frontend && npx playwright install chromium)
PATH="$PWD/.venv/bin:$PATH" npm --prefix frontend run test:browser
```

### Check the batch runtime

With the runtime dependencies installed, use the tiny CPU models for a cache check without downloads. The second command runs a separate real-model HTTP check, starting and stopping its own loopback servers. It compares output and usage, mixes prompt lengths, and checks overlapping requests and disconnect recovery.

```sh
PYTHONPATH=src .venv/bin/python tests/cache_parity.py
PYTHONPATH=src:tests .venv/bin/python tests/real_batch_smoke.py --device cpu
```

On Apple Silicon, repeat with `--device mps`. Add `--profile configs/qwen2.5-0.5b.toml` to test Qwen or `--float32` to investigate precision-sensitive differences.
