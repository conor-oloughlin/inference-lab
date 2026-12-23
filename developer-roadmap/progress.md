# Work progress

Use one row per story. Status values are Planned, In progress, In review, Verification pending, Blocked, and Done. Use Verification pending when implementation has merged and an acceptance check still needs evidence. Mark Done once the acceptance criteria are verified and the changes are merged. Record ownership before starting. Use the notes column for blockers, verification, and handoffs. See [workstreams](workstreams.md) for assignment and [stories](stories.md) for acceptance criteria.

| Story | Workstream | Owner | Status | Notes |
| --- | --- | --- | --- | --- |
| IL-001 | `runtime` | model_config | Done | `feat/mvp-model-config` at `942fe70`. Configuration tests passed. See runtime handoff below. |
| IL-002 | `api` | api_contracts | Done | `feat/mvp-api-contracts` at `f29d707`. Draft contracts and fixtures verified. See serving handoff below. |
| IL-003 | `runtime` | runtime_il003 | Verification pending | [PR #4](https://github.com/conor-oloughlin/inference-lab/pull/4). Both pinned checkpoints passed on CPU. Real MPS smoke remains pending. |
| IL-004 | `api` | api_il004 | Verification pending | [PR #3](https://github.com/conor-oloughlin/inference-lab/pull/3). Ready-model integration verified with the pinned SmolLM2 checkpoint on arm64 CPU. Integration merge pending in [IL-007](handoffs/il-007-scheduler.md). |
| IL-005 | `api` | codex | In review | `feat/il-005-json-completions`. SDK loopback and real CPU completion verified. [Handoff](handoffs/il-005-json-completions.md). |
| IL-006 | `api` | codex | In review | `codex/il-006-streaming`. SSE and SDK compatibility verified. [Handoff](handoffs/il-006-streaming.md). |
| IL-007 | `scheduler` | codex | In progress | `codex/il-007-scheduler`. 69 tests passed. CPU readiness, discovery, and scheduled generation verified. [Handoff](handoffs/il-007-scheduler.md). Merge pending. |
| IL-008 | `scheduler` | codex | Verification pending | [PR #8](https://github.com/conor-oloughlin/inference-lab/pull/8) merged. All four HTTP recovery checks passed on the IL-006 branch. Close after IL-006 merges. [Handoff](handoffs/il-008-cancellation-recovery.md). |
| IL-009 | `measurement` | codex | In review | `feature/il-009-serving-metrics`. 108 tests passed, including loopback SDK and cancellation checks. [Handoff](handoffs/il-009-serving-metrics.md). |
| IL-010 | `measurement` | codex | In review | `feature/il-010-benchmark-cli`. Verified the CLI at concurrency 1 and 4 with the fake backend. [Handoff](handoffs/il-010-benchmark-cli.md). |
| IL-011 | `measurement` | codex | In review | `feature/il-011-m2-max-baseline`. Real MPS benchmark at concurrency 1 and 4 verified. [Handoff](handoffs/il-011-m2-max-baseline.md). |
| IL-012 | `api` | codex | In review | `feature/il-012-deterministic-ci`. 121 deterministic tests passed locally on Python 3.11. [Handoff](handoffs/il-012-deterministic-ci.md). |
| IL-013 | `api` | codex | In review | `feature/il-013-quickstart`. Verified M2 Max setup, model switch, CPU smoke, benchmarks, and browser comparison. [Handoff](handoffs/il-013-quickstart.md). |
| IL-014 | `measurement` | codex | In review | `feature/il-014-browser-lab`. Browser smoke passed with fixture and M2 Max exports. [Handoff](handoffs/il-014-browser-lab.md). |

## Handoffs

### IL-001 to model execution

`feat/mvp-model-config` (`942fe70`) adds the TOML parser, an example profile, tests, the configuration guide, and decision record 0002. The parser returns a typed Hub or local checkpoint source, an explicit device, and `trust_remote_code=False`. Relative checkpoint paths are interpreted from the profile's location.

IL-003 can build on `load_config(path)`. At startup, the runtime should check device availability and checkpoint compatibility, pass the remote-code setting to both loaders, and report the resolved model identity and context window. Pin and verify the two public example checkpoints in IL-003. The example in IL-001 uses a placeholder. All 16 configuration tests passed without loading a model or checking GPU availability.

### IL-002 to API, runtime, scheduler, and measurement

`feat/mvp-api-contracts` (`f29d707`) adds the HTTP draft in `docs/api-contract.md`, internal interfaces in `developer-roadmap/contracts/serving.md`, decision record 0003, a Python package scaffold, a deterministic fake backend, and HTTP fixtures.

- **API (IL-004–IL-006).** Implement the documented model, health, and completions endpoints. Verify JSON and SSE against the OpenAI Python SDK once the HTTP server can run.
- **Runtime and scheduler (IL-003, IL-007, IL-008).** Build against `Backend`, `ModelInfo`, and `Scheduler` in `src/inference_lab/contracts/__init__.py`. Use the fake backend to verify queued cancellation and preserve worker capacity until active inference actually exits.
- **Measurement (IL-009, IL-010).** Use the recorder ownership table and HTTP fixtures. Request `stream_options.include_usage` for final server-reported token counts, and treat missing usage on interrupted streams as unavailable.

The branches build on the same initial documentation commit and are available in separate local worktrees. A temporary combined checkout passed all 23 unit tests and Markdown link checks. The HTTP server, SDK integration tests, and real-model or device verification remain planned in their respective stories.

### IL-003 and IL-004 to scheduling and completions

[IL-003 PR #4](https://github.com/conor-oloughlin/inference-lab/pull/4) exposes `inference_lab.runtime.load_backend(config)` and the pinned model profiles. The branch handoff is `developer-roadmap/handoffs/il-003-model-execution.md`. Both checkpoints passed on CPU, including token accounting. The runtime returned an actionable error for unavailable MPS in the test session. Confirm real MPS generation before closing IL-003.

[IL-004 PR #3](https://github.com/conor-oloughlin/inference-lab/pull/3) provides `create_app(initialize=...)` and a shared snapshot for model discovery and completion validation. The branch handoff is `developer-roadmap/handoffs/il-004.md`. Probe tests and the local HTTP smoke passed. IL-007 supplies worker availability and shutdown wiring and unblocks final readiness verification.

Both implementation PRs have merged. The two branches passed 56 deterministic tests in a combined checkout. The [pickup guide](workstream-pickup.md) lists next steps by workstream.
