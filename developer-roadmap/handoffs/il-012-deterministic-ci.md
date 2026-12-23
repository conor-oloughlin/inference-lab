# IL-012 · Deterministic CI checks

[Story](../stories.md#il-012-run-deterministic-checks-in-ci)

Branch `feature/il-012-deterministic-ci` adds a GitHub Actions check on pull
requests to `main` and pushes to `main`. It runs the
[quickstart test commands](../../docs/getting-started.md#run-deterministic-tests)
on Ubuntu 24.04 with Python 3.11. Run the
[real-model smoke command](../../docs/model-configuration.md#run-a-local-completion)
separately when checking inference on CPU or MPS.

## Verification

A fresh Python 3.11.5 environment on macOS passed all 121 tests with zero skips.
The run covered SDK loopback requests, scheduler timeout and cancellation
recovery, metrics, and benchmark fixtures. It ran without the model runtime
dependencies or checkpoint downloads. The pull request checks record the hosted
Ubuntu run.
