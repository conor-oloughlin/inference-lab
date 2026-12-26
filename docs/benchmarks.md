# Streaming benchmarks

Use the [quickstart](getting-started.md#run-a-benchmark) to run the same workload
at two concurrency levels. The client only needs the `benchmark` install extra
and a reachable completions endpoint. Run `python -m inference_lab.benchmark --help`
for the CLI options.

See the [Apple M2 Max baseline](baselines/m2-max-smollm2-135m.md) for measured
concurrency 1 and 4 results, the original exports, and reproduction commands.

- `--workload` takes a UTF-8 JSON object with a `name`, an ordered non-empty
  array of `prompts`, and a positive integer `max_tokens` that caps each prompt. Optional per-prompt arrays are described below.
- `--concurrency` sets the maximum concurrent requests and defaults to 1.
  `--warmup-requests` defaults to 2 and accepts 0. Warm-up cycles through the
  prompts as needed. Measurement processes the workload once after warm-up ends,
  including when warm-up attempts fail.
- `--timeout-seconds` defaults to 130 and covers connecting, waiting for
  headers, and reading the stream. Each prompt gets one attempt per phase pass.
- `--output` writes the JSON export, replacing a prior file at that path
  atomically. A completed run with request failures still produces an export
  and exits successfully. Invalid inputs and write errors exit unsuccessfully.

## Serving metadata

Pass `--metadata path/to/metadata.json` to describe the environment that served
the responses. Use the effective device and precision and the resolved
checkpoint revision. The same input works for a local or remote server. Every
field is optional and may be `null`.

```json
{
  "checkpoint_id": "example/checkpoint",
  "revision": "resolved-checkpoint-revision",
  "hardware": "Apple M2 Max",
  "backend": "PyTorch Transformers",
  "device": "mps",
  "precision": "float16",
  "software_versions": {"torch": "2.6.0", "transformers": "4.57.6"}
}
```

## JSON export version 1

| Field | Meaning |
| --- | --- |
| `schema_version` | Integer `1`. |
| `model` | Requested `alias` and supplied `checkpoint_id` and `revision`. |
| `server` | Supplied `hardware`, `backend`, `device`, `precision`, and `software_versions`. Missing serving metadata is `null`. |
| `client.software_versions` | The client environment's `python`, `httpx`, and `inference_lab` versions where available. |
| `workload` | `name`, `sha256` of the exact workload file bytes, and `prompt_count`. |
| `generation` | The submitted `max_tokens`, `stream`, and `stream_options.include_usage` settings. |
| `concurrency`, `timeout_seconds` | Configured in-flight limit and per-request deadline. |
| `warmup`, `measurement` | Separate windows with UTC `started_at` and `ended_at`, monotonic `duration_seconds`, and `outcomes`. A skipped warm-up has equal timestamps, zero duration, and zero counts. |

Both windows count `success`, `rejected`, `timeout`, and `failed`. Success
requires a finish chunk followed by `[DONE]`. A 429 response or `queue_full`
error is a rejection. A 504 response, `request_timeout` error, or client
deadline expiry is a timeout. Other HTTP, transport, and stream errors,
including a premature EOF, count as failures.

| Measurement field | Definition |
| --- | --- |
| `request_throughput_rps` | Successful requests divided by the full measurement window in seconds. |
| `output_throughput_tokens_per_second` | Sum of successful requests' final server-reported completion tokens divided by the same window. The value is `null` when there are no successes or any successful request lacks usable usage. |
| `usage_samples` | Number of successful requests with a usable completion-token count, including a reported zero. |
| `latency_ms` | Client request dispatch through receipt of `[DONE]` for each successful request. |
| `time_to_first_content_ms` | Client request dispatch through the first non-empty text chunk, sampled on successful requests with content. |

Both timing summaries have a `samples` count and nearest-rank `p50`, `p95`,
and `p99` fields in milliseconds. An empty sample has `null` percentiles.
Timing includes any network and server queue delay. The phase duration covers
all attempts, including failures. Prompt text, completion text, and error
bodies are omitted from the export.

The [concurrency 1 fixture](../tests/fixtures/benchmark/run-concurrency-1.json)
and [concurrency 4 fixture](../tests/fixtures/benchmark/run-concurrency-4.json)
show complete and partially unavailable measurements for import tests.

## Scheduler measurements

For an isolated local server, add `--server-metrics`. The CLI samples the same origin's `/api/lab/metrics` after warm-up and again after measurement. Existing exports and endpoints without the new counters work with the default client-only mode.

```sh
.venv/bin/python -m inference_lab.benchmark \
  --endpoint http://127.0.0.1:8000/v1/completions --model smollm2-135m \
  --workload benchmarks/workloads/mixed.json --concurrency 4 --server-metrics \
  --output benchmark-results/mixed.json
```

The optional `measurement.engine` object records scheduler mode, effective slots, dispatch window, prefill chunk limit and managed KV bytes. It reports mean queue wait, time to first token and inter-token time in ms, mean rows per forward, mean fraction of reserved cache positions occupied at step boundaries, and prefill and decode tokens per second over the measured client window. Missing samples yield null. Server metrics include partial work. Use final usage for successful output throughput. First content can follow the first generated token because the tokenizer buffers text.

Other traffic can contaminate these server-wide counters. A recorder restart, invalid counter delta or request-count mismatch fails the opt-in run. Repeat on an idle server or omit the flag to save client results independently.

### Workloads

- [Decode](../benchmarks/workloads/decode.json) uses short prompts with 96-token budgets.
- [Prefill](../benchmarks/workloads/prefill.json) uses longer prompts with eight-token budgets.
- [Mixed](../benchmarks/workloads/mixed.json) combines prompt lengths and per-request budgets.
- [Staggered](../benchmarks/workloads/staggered.json) releases prompts at 50 ms intervals with different budgets.

Optional `token_budgets` and `arrival_offsets_ms` arrays each have one integer per prompt. Budgets range from 1 to `max_tokens`. Nondecreasing, nonnegative offsets set earliest dispatch times relative to measurement start. Concurrency still limits in-flight work. Warm-up cycles the budgets without arrival delays. The CLI exports both arrays when supplied. Actual outputs can finish early at EOS.
