# MVP HTTP API

The [local server](getting-started.md) implements liveness, readiness, model discovery, and JSON text completions. With a model profile, startup loads the backend and starts one inference worker.

| Method and path | Status | Behavior |
| --- | --- | --- |
| `GET /v1/models` | Implemented | List the single loaded model by its public alias. |
| `GET /health/live` | Implemented | Return HTTP 200 and `{"status":"live"}` while the HTTP process can respond. |
| `GET /health/ready` | Implemented | Return HTTP 200 and `{"status":"ready"}` once the configured model and worker can accept work. Otherwise return HTTP 503 and `{"status":"not_ready"}`. |
| `POST /v1/completions` | Implemented for JSON | Return one text completion. Server-Sent Events are planned. |
| `GET /metrics` | Planned | Expose aggregate metrics in Prometheus text format. |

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

## JSON completions

Send a JSON object containing the following fields.

| Field | Value |
| --- | --- |
| `model` | The alias returned by model discovery. Required. |
| `prompt` | One non-empty string. Required. |
| `max_tokens` | Positive integer output budget. Required. |
| `stream` | Optional. Omit it or set it to `false`. |

Unknown fields, invalid values, `stream: true`, and `stream_options` return HTTP 400. The server rejects requests that exceed its prompt or output limits or the model context window. For context validation it uses the model tokenizer's prompt count plus the requested output budget.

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

## Planned streaming

The planned streaming mode will accept `stream: true` and the optional boolean `stream_options.include_usage`, which defaults to false.

A request with `"stream":true` returns HTTP 200 and `Content-Type: text/event-stream` after the first response event is available. Each event begins with `data:` and ends with a blank line. Text chunks keep the response's ID, creation time, model alias, and choice index. Their `finish_reason` is null until the finish chunk, which carries an empty text field and the final reason.

When `stream_options.include_usage` is true, ordinary chunks carry `"usage":null`. An extra chunk with `"choices":[]` and total usage follows the finish chunk. Every successful stream ends with `data: [DONE]`. A failed or interrupted stream may have no usage totals. Benchmark clients should record missing usage as unavailable and measure time to first content from the first non-empty text chunk. The wire conventions follow the [OpenAI legacy Completions reference](https://developers.openai.com/api/reference/resources/completions/methods/create).

If a request fails before sending headers, the server returns its normal HTTP error. After headers have been sent, the server emits one data event with the same JSON error envelope and closes the stream without `[DONE]`. A connection that closes without a success marker is incomplete. The [OpenAI Python SDK stream implementation](https://github.com/openai/openai-python/blob/main/src/openai/_streaming.py) interprets a top-level error in a legacy stream as an exception. SDK integration tests will verify the behavior against Inference Lab once the server exists.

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
| 429 | `queue_full` | `rate_limit_error` | Queue admission would exceed capacity. |
| 503 | `model_not_ready` | `server_error` | The model or worker is unavailable. |
| 504 | `request_timeout` | `server_error` | The request deadline expired before completion. |
| 500 | `inference_failed` | `server_error` | Model preparation or generation failed. |

`param` names a request field when helpful and is otherwise null. Error messages omit prompt text, generated content, local checkpoint paths, and tracebacks. JSON requests have a 120-second deadline measured from submission. The worker checks it when it takes a request. Timers for waiting and active requests, and cancellation on HTTP disconnect, are planned.

## SDK compatibility

Point the OpenAI Python SDK at the local `/v1` base URL and call `client.completions.create(...)` with the supported fields. The compatibility test runs this JSON request over loopback. The contract covers the text completions subset. Chat, embeddings, and Responses are outside MVP scope.
