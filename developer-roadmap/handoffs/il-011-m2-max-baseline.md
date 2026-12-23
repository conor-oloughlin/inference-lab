# IL-011 · M2 Max baseline

[Story](../stories.md#il-011-record-the-m2-max-baseline) ·
[Baseline report](../../docs/baselines/m2-max-smollm2-135m.md)

Branch `feature/il-011-m2-max-baseline` records the real MPS baseline against
`d163e0a` using the IL-010 benchmark and IL-009 serving metrics. The report
links to the original schema-v1 exports, serving metadata, and Prometheus
scrapes for concurrency 1 and 4. IL-013 can link the report in the release
quickstart. IL-014 can import the two JSON exports for the real-run comparison.

## Verification

- The pinned SmolLM2 checkpoint generated non-empty text on the Apple M2 Max
  at float16 with PyTorch 2.7.1 and Transformers 4.57.6. The smoke check
  reported 5 prompt tokens and 12 completion tokens. The initial PyTorch
  2.6.0 smoke attempt hit an MPS attention shape error.
- Each load returned final usage for 16 measured successes after two
  successful warm-ups. The client exports and the server counters agree
  across their respective windows. The report records the 9 first-content
  samples per load and verifies its tables against the original artifacts.
- `PYTHONPATH=src python -m unittest discover -s tests` passed 121 tests in
  the feature environment. Documentation links and `git diff --check`
  passed. The real MPS result covers the SmolLM2 profile. Qwen's MPS
  verification remains separate under IL-003 and IL-013.
