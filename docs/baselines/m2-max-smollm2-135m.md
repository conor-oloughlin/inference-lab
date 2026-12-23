# Apple M2 Max streaming baseline

This run compares one and four concurrent streaming clients on a local Apple
M2 Max with a 12-core CPU, 30-core GPU, and 32 GB unified memory. The client
and server ran on the same Mac on macOS 14.6.1 (23G93). The tested code was
commit `d163e0ae8d84ba933160221153624b30a00bdeba`.

The [SmolLM2 profile](../../configs/smollm2-135m.toml) pins
`HuggingFaceTB/SmolLM2-135M-Instruct` at
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. A real generation smoke test
confirmed MPS, float16, a 2,048-token context window, and non-empty output
with 5 prompt tokens and 12 completion tokens. PyTorch 2.6.0 aborted during
the initial MPS smoke check with an attention shape error. The smoke check
and both measured runs used PyTorch 2.7.1. [PyTorch issue](https://github.com/pytorch/pytorch/issues/149132)

## Run conditions

- Python 3.11.5, Transformers 4.57.6, Tokenizers 0.22.2, NumPy 2.4.6, Hugging
  Face Hub 0.36.2, and Safetensors 0.8.0. The server used Inference Lab
  0.1.0.dev0, FastAPI 0.168.4, Starlette 1.11.2, and Uvicorn 0.58.0. The
  client used HTTPX 0.29.0. [Serving metadata](../../benchmarks/baselines/m2-max-smollm2-135m/serving-metadata.json)
- Each load ran against a fresh loopback server with one worker, eight
  waiting slots, a 2,048-token prompt limit, a 256-token output limit, and
  a 120-second server deadline. The client deadline was 130 seconds. No
  other completions were sent to either server.
- Each run sent two warm-up requests and then the same 16 prompts with a
  budget of 32 new tokens per request. Generation was greedy and every
  request asked for final stream usage. The benchmark ran concurrency 1
  first and concurrency 4 second. [Workload](../../benchmarks/workloads/short-prompts.json)

## Results

### Client streaming measurements

The measured windows began at 18:10:17 UTC for concurrency 1 and 18:10:39
UTC for concurrency 4 on December 23, 2026. Throughput uses the full measured
window and excludes warm-up. Completion latency covers client dispatch
through the final SSE marker. Time to first content covers client dispatch
through the first non-empty text chunk. Seven successful streams at each
load had no non-empty chunk, so they contributed to completion latency and
usage but had no first-content timing. [Concurrency 1 JSON](../../benchmarks/baselines/m2-max-smollm2-135m/concurrency-1.json) · [Concurrency 4 JSON](../../benchmarks/baselines/m2-max-smollm2-135m/concurrency-4.json)

| Metric | Concurrency 1 | Concurrency 4 |
| --- | ---: | ---: |
| Measurement window (s) | 14.732 | 14.632 |
| Successful requests/s | 1.09 | 1.09 |
| Output tokens/s from final usage | 19.41 | 19.55 |
| Measured output tokens from final usage | 286 | 286 |
| Completion latency p50 (ms) | 1206.5 | 3437.6 |
| Completion latency p95 (ms) | 1717.4 | 4825.0 |
| Completion latency p99 (ms) | 1717.4 | 4825.0 |
| Time to first content p50 (ms) | 88.9 | 2008.9 |
| Time to first content p95 (ms) | 177.6 | 3364.4 |
| Time to first content p99 (ms) | 177.6 | 3364.4 |
| Warm-up outcomes (success / rejected / timeout / failed) | 2 / 0 / 0 / 0 | 2 / 0 / 0 / 0 |
| Measured outcomes (success / rejected / timeout / failed) | 16 / 0 / 0 / 0 | 16 / 0 / 0 / 0 |
| Measured successes with final usage | 16 | 16 |
| Time to first content observations | 9 | 9 |

With 16 completion latency samples and 9 first-content samples, the
nearest-rank p95 and p99 both select the largest observation in each
series.

### Server metrics

The Prometheus counters and histograms were zero immediately before each
CLI run. The final scrapes cover both warm-up requests and all 16 measured
requests. Each scrape accounted for 18 successes and zero other outcomes.
The generated-token counter includes the 286 measured tokens plus 64
warm-up tokens at each load. Request duration covers route entry through
the final response write. Queue wait covers scheduler admission through
worker dispatch. [Metrics definitions](../api-contract.md#serving-metrics) · [Concurrency 1 scrape](../../benchmarks/baselines/m2-max-smollm2-135m/metrics-concurrency-1.prom) · [Concurrency 4 scrape](../../benchmarks/baselines/m2-max-smollm2-135m/metrics-concurrency-4.prom)

| Metric | Concurrency 1 | Concurrency 4 |
| --- | ---: | ---: |
| Request duration observations | 18 | 18 |
| Mean request duration (ms) | 1014.8 | 3313.1 |
| Queue wait observations | 18 | 18 |
| Mean queue wait (ms) | 0.1 | 2280.5 |
| Generated tokens | 350 | 350 |
| Final queue depth | 0 | 0 |

Both loads delivered about 1.09 successful requests per second. Output
throughput was 19.41 tokens/s at concurrency 1 and 19.55 tokens/s at
concurrency 4, a 0.7% difference. Mean scheduler wait rose from 0.1 ms to
2,280.5 ms, and median client completion latency rose from 1.21 s to
3.44 s. The extra clients spent time waiting for the single worker and
neither load reached the queue's rejection limit. One measured pass at
each concurrency leaves the saturation point and run-to-run variation
unmeasured.

## Reproduce the run

From the repository root on the M2 Max, prepare a Python 3.11 environment
using the measured package versions.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api,api-test,benchmark]' -r requirements/runtime.txt \
  'torch==2.7.1' 'transformers==4.57.6' 'tokenizers==0.22.2' 'numpy==2.4.6' \
  'huggingface-hub==0.36.2' 'safetensors==0.8.0' \
  'fastapi==0.168.4' 'starlette==1.11.2' 'uvicorn==0.58.0' \
  'httpx==0.29.0' 'openai==2.54.0'

unset PYTORCH_ENABLE_MPS_FALLBACK
python -m inference_lab.smoke configs/smollm2-135m.toml --max-tokens 12 --json
```

The recorded runs used the pinned snapshot from the local Hugging Face cache
with `HF_HUB_OFFLINE=1`. For a cold cache, run the smoke command with Hub
access first. Check that the smoke metadata agrees with the serving metadata
JSON. If reproducing on another machine or software stack, copy that file,
update it with the observed settings, and pass the copy to `--metadata`.

Start the server in one terminal. Use the same command for each load and
stop the server between loads so the serving counters start from zero.

```bash
unset PYTORCH_ENABLE_MPS_FALLBACK
python -m inference_lab.server --model-config configs/smollm2-135m.toml \
  --host 127.0.0.1 --port 8011 --queue-capacity 8 \
  --max-prompt-tokens 2048 --max-output-tokens 256
```

In another terminal with the environment active, run this block with
`concurrency=1`. After restarting the server, run it with `concurrency=4`.
Wait for readiness and confirm the discovered alias is `smollm2-135m` before
scraping and submitting the workload.

```bash
endpoint=http://127.0.0.1:8011
out=benchmark-results/il-011
metadata=benchmarks/baselines/m2-max-smollm2-135m/serving-metadata.json
concurrency=1
mkdir -p "$out"

curl -fsS "$endpoint/health/ready"
curl -fsS "$endpoint/v1/models"
curl -fsS "$endpoint/metrics" > "$out/metrics-before-$concurrency.prom"
python -m inference_lab.benchmark \
  --endpoint "$endpoint/v1/completions" \
  --model smollm2-135m --workload benchmarks/workloads/short-prompts.json \
  --concurrency "$concurrency" --warmup-requests 2 --timeout-seconds 130 \
  --metadata "$metadata" --output "$out/concurrency-$concurrency.json"
curl -fsS "$endpoint/metrics" > "$out/metrics-concurrency-$concurrency.prom"
```
