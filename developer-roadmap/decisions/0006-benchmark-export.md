# 0006 · Export client-observed benchmark runs

**Status** Accepted. [0008](0008-iteration-scheduling.md) adds opt-in isolated server measurements.

## Context

IL-010 measures serving performance for a fixed workload. IL-011 needs
reproducible runs for its baseline, and IL-014 needs a stable format for
comparing saved runs, including those collected against a separate host.

## Decision

Measure streaming completions at the HTTP client. Export versioned JSON with
separate warm-up and measurement windows, the exact workload file digest,
generation settings, bounded outcome counts, and client timing summaries.
Use the server's final usage from successful streams for token throughput.
When any successful stream is missing usage, publish a null token rate and
include the usage sample count. Accept effective serving metadata from the
operator because the discovery API exposes only the model alias.

## Alternatives

Using IL-009 counters would mix this workload with other requests on the same
server. The counters include partial tokens from failed work and describe the
server's observation window. Estimating token totals from streamed chunks
would make the results depend on how the server packets the text.

## Consequences

Latency includes network and server queue time. The client can compare runs
without scraping metrics or accessing the serving host. The
[export reference](../../docs/benchmarks.md#json-export-version-1) defines
version 1 and links to examples for browser import tests.
