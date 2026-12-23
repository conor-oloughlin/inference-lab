# IL-010 · Streaming benchmarks

[Story](../stories.md#il-010-run-and-export-a-reproducible-benchmark)

Branch `feature/il-010-benchmark-cli` starts from `e883498`. The
[quickstart](../../docs/getting-started.md#run-a-benchmark) runs the
[fixed workload](../../benchmarks/workloads/short-prompts.json) at concurrency
1 and 4. Use `--metadata` to record the resolved checkpoint revision,
hardware, and effective serving settings.

## Verification

`PYTHONPATH=src python -m unittest discover -s tests` passed all 121 tests
with the API and API test extras on Python 3.13. The loopback test ran the
CLI at concurrency 1 and 4 against the real HTTP and scheduler paths with
a deterministic backend. Each export recorded two warm-up successes,
16 measured successes, and usage for all 16 measured requests. HTTP fixtures
covered overload, timeouts, midstream failures, truncated streams, and
unavailable usage. Local documentation links and anchors passed.

## Next stories

IL-011 uses the quickstart commands and operator metadata to collect the real
M2 Max baseline. IL-014 can implement its local file import against
[version 1 of the export](../../docs/benchmarks.md#json-export-version-1).
The [concurrency 1 fixture](../../tests/fixtures/benchmark/run-concurrency-1.json)
has complete measurements. The
[concurrency 4 fixture](../../tests/fixtures/benchmark/run-concurrency-4.json)
has partial usage, missing server metadata, and mixed outcomes.
