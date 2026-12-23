# Getting started

## Start the local server

From the repository root, install the API extras in a Python 3.11 or newer environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api]'
```

To load a model at startup, install the runtime dependencies and pass a TOML model profile.

```bash
python -m pip install -r requirements/runtime.txt
python -m inference_lab.server --model-config configs/smollm2-135m.toml
```

The checked-in profiles select MPS. For CPU, copy a profile and set its [device field](model-configuration.md) to `"cpu"`. The first run with a Hub profile can download the pinned checkpoint. The server binds to `127.0.0.1:8000` by default. Use `--host` and `--port` to change the bind address.

```bash
curl -i http://127.0.0.1:8000/health/live
curl -i http://127.0.0.1:8000/health/ready
curl -i http://127.0.0.1:8000/v1/models
```

Liveness returns HTTP 200 while the process can respond. Readiness and discovery return HTTP 503 until the model and worker are available. Discovery then lists the model by its public alias. Running `python -m inference_lab.server` without `--model-config` starts in probe-only mode.

## Request a completion

After readiness returns HTTP 200, use the alias from model discovery. This example uses the SmolLM2 profile.

```bash
curl -fsS http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m","prompt":"The capital of France is","max_tokens":8}'
```

The response includes the text and finish reason in `choices[0]` and the token counts in `usage`. To use the OpenAI Python SDK, install it in your client environment with `python -m pip install 'openai>=2.14,<3'`.

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local") as client:
    completion = client.completions.create(
        model="smollm2-135m", prompt="The capital of France is", max_tokens=8
    )
    print(completion.choices[0].text)
```

## Stream a completion

Set `stream` to `true` to receive text as it becomes available. The `-N` flag tells curl to display each event as it arrives.

```bash
curl -fsSN http://127.0.0.1:8000/v1/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"smollm2-135m","prompt":"The capital of France is","max_tokens":8,"stream":true}'
```

```python
from openai import OpenAI

with OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local") as client:
    with client.completions.create(
        model="smollm2-135m", prompt="The capital of France is", max_tokens=8,
        stream=True, stream_options={"include_usage": True},
    ) as chunks:
        for chunk in chunks:
            if chunk.choices:
                print(chunk.choices[0].text, end="", flush=True)
            if chunk.usage:
                print(f"\n{chunk.usage.completion_tokens} output tokens")
```

The optional usage chunk arrives after the finish chunk and has an empty `choices` list. Closing the connection signals cancellation. See the [HTTP API contract](api-contract.md#streaming-completions) for stream termination and error handling.

## Serving limits

| Flag | Default | What it controls |
| --- | --- | --- |
| `--queue-capacity` | 8 | Maximum waiting requests, excluding the single active request. Use 0 to allow only the active request. |
| `--max-prompt-tokens` | 2048 | Positive maximum number of prompt tokens, including special tokens. |
| `--max-output-tokens` | 256 | Positive maximum number of requested new tokens per generation. |

The prompt and requested output together must fit within the model's effective context window. The scheduler rejects requests that exceed its limits and keeps readiness healthy when the queue is full. Each completion has a 120-second deadline that covers waiting and generation. See the [HTTP API contract](api-contract.md) for supported fields and error codes.

## Inspect serving metrics

```sh
curl -fsS http://127.0.0.1:8000/metrics
```

Scrape this endpoint before and after sending completions to see request outcomes, latency, queue depth and wait, and generated tokens. The [metrics reference](api-contract.md#serving-metrics) defines the measurements and units.

## Run a benchmark

With the server ready, install the benchmark client and run the checked-in workload
at two concurrency levels. Use the alias returned by `GET /v1/models`.

```bash
python -m pip install -e '.[benchmark]'

for concurrency in 1 4; do
  python -m inference_lab.benchmark \
    --endpoint http://127.0.0.1:8000/v1/completions \
    --model smollm2-135m \
    --workload benchmarks/workloads/short-prompts.json \
    --concurrency "$concurrency" \
    --output "benchmark-results/concurrency-$concurrency.json"
done
```

Both runs make two warm-up requests before measuring the same 16 prompts. Use
`--metadata` to capture the serving host and model revision. The
[benchmark reference](benchmarks.md) explains the metadata file and export fields.

## Open the Performance Lab

Build the browser app from a repository checkout with Node.js 20.19+ on the
20.x line or Node.js 22.12+.

```sh
npm --prefix frontend ci
npm --prefix frontend run build
```

Start or restart the [local server](#start-the-local-server) from the same
checkout and open [Performance Lab](http://127.0.0.1:8000/lab).
**Live metrics** updates automatically. Send a completion or run a benchmark
to see activity. If the feed goes stale or disconnects, the lab labels the last
recorded values and retries. An idle sample can have zero queue depth and
throughput.

In **Compare runs**, choose the concurrency 1 JSON export as the **Reference
run** and the concurrency 4 export as the **Candidate run**. The comparison
shows results from the measured window, marks settings that changed, and labels
unavailable values. You can use your own exports from the previous section or
open the original [M2 Max concurrency 1](../benchmarks/baselines/m2-max-smollm2-135m/concurrency-1.json)
and [concurrency 4](../benchmarks/baselines/m2-max-smollm2-135m/concurrency-4.json)
files from your checkout. The lab reads files locally in the browser. Run new
experiments with the benchmark CLI.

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

To check the browser lab, build it as above and run the frontend tests. The
browser smoke check starts FastAPI with a deterministic backend.

```sh
npm --prefix frontend test
(cd frontend && npx playwright install chromium)
npm --prefix frontend run test:browser
```
