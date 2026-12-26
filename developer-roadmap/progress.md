# Work progress

Use one row per story. Status values are Planned, In progress, In review, Verification pending, Blocked, and Done. Use Verification pending when implementation has merged and an acceptance check still needs evidence. Mark Done once the acceptance criteria are verified and the changes are merged. Record ownership before starting. Use the notes column for blockers, verification, and handoffs. See [workstreams](workstreams.md) for assignment and [stories](stories.md) for acceptance criteria.

| Story | Workstream | Owner | Status | Notes |
| --- | --- | --- | --- | --- |
| IL-001 | `runtime` | model_config | Done | `feat/mvp-model-config` at `942fe70`. Configuration tests passed. See runtime handoff below. |
| IL-002 | `api` | api_contracts | Done | `feat/mvp-api-contracts` at `f29d707`. Draft contracts and fixtures verified. See serving handoff below. |
| IL-003 | `runtime` | runtime_il003 | Done | [PR #4](https://github.com/conor-oloughlin/inference-lab/pull/4) merged. Both pinned models verified on MPS and CPU. See IL-013. |
| IL-004 | `api` | api_il004 | Done | [PR #3](https://github.com/conor-oloughlin/inference-lab/pull/3) merged. Live discovery and readiness verified in IL-013. |
| IL-005 | `api` | codex | Done | [PR #9](https://github.com/conor-oloughlin/inference-lab/pull/9) merged. JSON SDK loopback and CPU completion verified. |
| IL-006 | `api` | codex | Done | [PR #10](https://github.com/conor-oloughlin/inference-lab/pull/10) merged. SSE and SDK tests passed. |
| IL-007 | `scheduler` | codex | Done | [PR #7](https://github.com/conor-oloughlin/inference-lab/pull/7) merged. Bounded queue, readiness and CPU generation verified. |
| IL-008 | `scheduler` | codex | Done | [PR #8](https://github.com/conor-oloughlin/inference-lab/pull/8) merged. All four HTTP recovery checks passed with IL-006. |
| IL-009 | `measurement` | codex | Done | [PR #11](https://github.com/conor-oloughlin/inference-lab/pull/11) merged. Counters, histograms and cancellation checks passed. |
| IL-010 | `measurement` | codex | Done | [PR #12](https://github.com/conor-oloughlin/inference-lab/pull/12) merged. Fixture and loopback exports verified. |
| IL-011 | `measurement` | codex | Done | [PR #13](https://github.com/conor-oloughlin/inference-lab/pull/13) merged. M2 Max baseline at concurrency 1 and 4 recorded. |
| IL-012 | `api` | codex | Done | [PR #14](https://github.com/conor-oloughlin/inference-lab/pull/14) merged. Hosted deterministic checks passed on main at `2cd1ede`. |
| IL-013 | `api` | codex | Done | [PR #16](https://github.com/conor-oloughlin/inference-lab/pull/16) merged. M2 Max setup, model switch, CPU smoke and browser checks passed. |
| IL-014 | `measurement` | codex | Done | [PR #15](https://github.com/conor-oloughlin/inference-lab/pull/15) merged. Browser smoke passed with fixture and M2 Max exports. |
| IL-015 | `scheduler` | codex | In review | `feature/il-015-continuous-batching`. Implementation and local verification complete. [Verification and remaining work](handoffs/il-015-continuous-batching.md). |

## Historical handoffs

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
