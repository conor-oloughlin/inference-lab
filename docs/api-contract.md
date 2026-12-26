# MVP HTTP API

The [local server](getting-started.md) implements liveness, readiness, model discovery, and JSON and streaming text completions. With a model profile, startup loads the backend and starts one inference worker.

| Method and path | Status | Behavior |
| --- | --- | --- |
| `GET /v1/models` | Implemented | List the single loaded model by its public alias. |
| `GET /health/live` | Implemented | Return HTTP 200 and `{"status":"live"}` while the HTTP process can respond. |
| `GET /health/ready` | Implemented | Return HTTP 200 and `{"status":"ready"}` once the configured model and worker can accept work. Otherwise return HTTP 503 and `{"status":"not_ready"}`. |
| `POST /v1/completions` | Implemented | Return one text completion as JSON or Server-Sent Events. |
| `GET /metrics` | Implemented | Expose aggregate metrics in Prometheus text format 0.0.4, including before model readiness. |

Health and discovery handlers read the current serving state without waiting for model execution. A full queue does not change readiness. When model discovery is called before readiness, it returns HTTP 503 with the `model_not_ready` error envelope defined below.

The ready model list contains only public information.

```json
{
  "object": "list",
  "data": [
    {"id": "local-model", "object": "model", "created": 1760000000, "owned_by": "local"}
  ]
}
```

## Completion requests

Send a JSON object containing the following fields.

| Field | Value |
| --- | --- |
| `model` | The alias returned by model discovery. Required. |
| `prompt` | One non-empty string. Required. |
| `max_tokens` | Positive integer output budget. Required. |
| `stream` | Optional boolean. Defaults to `false` for JSON. Set it to `true` to stream. |
| `stream_options` | Optional object accepted only when `stream` is `true`. Its only supported key is the boolean `include_usage`, which defaults to `false`. |

Unknown fields and invalid values return HTTP 400. The server rejects requests that exceed its prompt or output limits or the model context window. For context validation it uses the model tokenizer's prompt count plus the requested output budget.

## JSON completions

```json
{"model":"local-model","prompt":"Say hi","max_tokens":8}
```

A successful JSON response uses the legacy Completions shape.

```json
{
  "id":"cmpl_example",
  "object":"text_completion",
  "created":1760000000,
  "model":"local-model",
  "choices":[{"text":"Hello world","index":0,"logprobs":null,"finish_reason":"stop"}],
  "usage":{"prompt_tokens":6,"completion_tokens":2,"total_tokens":8}
}
```

The server generates the completion ID and records the Unix creation time in seconds. A finish reason of `stop` indicates natural termination, and `length` indicates that the configured output budget was reached. Usage comes from the backend's token counts.

## Streaming completions

```json
{"model":"local-model","prompt":"Say hi","max_tokens":8,"stream":true,"stream_options":{"include_usage":true}}
```

A streaming request returns HTTP 200 and `Content-Type: text/event-stream` when the first non-empty text chunk or the successful finish is available. Each UTF-8 event begins with `data:` and ends with a blank line. Text chunks keep the response's ID, creation time, model alias, and choice index. Their `finish_reason` is null until the finish chunk, which carries an empty text field and the final reason.

When `stream_options.include_usage` is true, ordinary chunks carry `"usage":null`. An extra chunk with `"choices":[]` and total usage follows the finish chunk. The default stream omits the usage field and usage chunk. Every successful stream ends with `data: [DONE]`. Benchmark clients should record missing usage as unavailable and measure time to first content from the first non-empty text chunk. The wire conventions follow the [OpenAI legacy Completions reference](https://developers.openai.com/api/reference/resources/completions/methods/create).

If a request fails before sending headers, the server returns its normal HTTP error. After headers have been sent, the server emits one data event with the same JSON error envelope and closes the stream without `[DONE]`. A connection that closes without a success marker is incomplete. The OpenAI Python SDK raises `APIError` for the streamed error envelope. See the [SDK stream implementation](https://github.com/openai/openai-python/blob/main/src/openai/_streaming.py).

## Errors

```json
{
  "error": {
    "message": "The inference queue is full. Try again later.",
    "type": "rate_limit_error",
    "code": "queue_full",
    "param": null
  }
}
```

| HTTP status before headers | Code | Type | Condition |
| --- | --- | --- | --- |
| 400 | `invalid_request` | `invalid_request_error` | Invalid JSON, field type, or unsupported parameter. |
| 400 | `token_limit_exceeded` | `invalid_request_error` | Prompt or output budget exceeds a configured limit or the model context. |
| 404 | `model_not_found` | `invalid_request_error` | The requested model alias differs from the loaded model. |
| 413 | `request_too_large` | `invalid_request_error` | The body exceeds `--max-request-bytes`, including for chunked requests. |
| 429 | `queue_full` | `rate_limit_error` | Queue admission would exceed capacity. |
| 503 | `model_not_ready` | `server_error` | The model or worker is unavailable. |
| 504 | `request_timeout` | `server_error` | The request deadline expired before completion. |
| 500 | `inference_failed` | `server_error` | Model preparation or generation failed. |

`param` names a request field when helpful and is otherwise null. Error messages omit prompt text, generated content, local checkpoint paths, and tracebacks. Both completion modes have a 120-second deadline measured from submission, including queue time. An HTTP disconnect signals cancellation to the scheduler. Active work retains the worker slot until inference exits and cleanup finishes.

## Serving metrics

`GET /metrics` returns `text/plain; version=0.0.4; charset=utf-8`. Counters and histograms start at zero for each server instance.

| Metric | Type | Meaning |
| --- | --- | --- |
| `inference_lab_requests_total` | Counter | One outcome per completion request, including rejections and disconnects. |
| `inference_lab_request_duration_seconds` | Histogram | Time from completion route entry through the final write or disconnect. Includes JSON and SSE. |
| `inference_lab_queue_depth` | Gauge | Current waiting requests. Active slots are excluded. |
| `inference_lab_queue_wait_seconds` | Histogram | Time from admission to worker dispatch. Includes immediate dispatch and excludes requests cancelled or expired before dispatch. |
| `inference_lab_generated_tokens_total` | Counter | Backend-reported completion tokens observed by the scheduler, including partial output from failed or cancelled requests. |

The worker also exposes the following Prometheus series.

| Series with the `inference_lab_` prefix | Meaning |
| --- | --- |
| `first_token_seconds`, `inter_token_seconds` | Histograms of admission to first generated token and gaps between observed tokens of a sequence. Both include tokens without visible text. |
| `active_sequences`, `max_batch_size` | Occupied slots and configured slot capacity. |
| `kv_used_tokens`, `kv_capacity_tokens`, `kv_allocated_bytes` | Valid positions, total positions and reserved tensor bytes in the explicit cache. Zero for serial, where Transformers manages storage. |
| `steps_total`, `batch_rows_total` | Forward steps and sum of participating rows. The serial path infers steps from observed token advances. |
| `prefill_tokens_total`, `decode_tokens_total` | Prompt tokens processed without padding and subsequent one-token decode inputs. The first output is predicted by prefill. |

The eight `outcome` values are `success`, `invalid`, `model_not_found`, `not_ready`, `overloaded`, `timeout`, `cancelled`, and `backend_error`. A client disconnect before the final write counts as `cancelled`. An SSE error uses the failure category even when headers have already sent HTTP 200. Metric labels omit prompt and completion text, model aliases, and request IDs.

All histograms use inclusive bounds in seconds at `0.001`, `0.005`, `0.01`, `0.025`, `0.05`, `0.1`, `0.25`, `0.5`, `1`, `2.5`, `5`, `10`, `30`, `60`, `120`, and `+Inf`. Bucket counts, observation counts, and sums accumulate from server startup. Use histogram bucket deltas over the interval you want to measure for percentile estimates.

### Browser lab snapshot

`GET /api/lab/metrics` returns an uncached JSON snapshot from the same recorder
as `/metrics`. The feed is available before model readiness and when the
frontend build is absent.

| Field | Meaning |
| --- | --- |
| `schema_version` | Integer `1`. |
| `instance_id` | Identity of the recorder. Changes on restart. |
| `started_at`, `collected_at` | UTC ISO timestamps for the recorder start and sample collection. |
| `queue_depth` | Number of requests waiting for the worker. |
| `request_outcomes` | Cumulative request count for each outcome listed above. |
| `generated_tokens_total` | Cumulative output tokens, including partial output from failed or cancelled work. |
| `request_duration_seconds` | Cumulative observation `count` and `sum_seconds`. |

The snapshot also includes count and sum for `queue_wait_seconds`, `first_token_seconds` and `inter_token_seconds`. Its `engine` object carries effective scheduler settings, the slot and cache gauges, and cumulative step, row and token totals. `kv_token_samples` sums the valid KV positions observed at step boundaries. These additions are optional when reading older snapshots.

The lab derives tokens per second and mean request latency from consecutive
samples within the same recorder instance. At least two fresh samples are
required. An interval with zero latency observations has no mean. Live
latency covers all recorded outcomes. Benchmark export latency covers
successful requests measured at the HTTP client.

## SDK compatibility

Point the OpenAI Python SDK at the local `/v1` base URL and call `client.completions.create(...)` with the supported fields. Loopback tests cover JSON, successful streaming, and an error after the first streamed chunk. The contract covers the text completions subset. Chat, embeddings, and Responses are outside MVP scope.
