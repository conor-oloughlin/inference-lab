# Work progress

Use one row per story. Status values are Planned, In progress, Blocked, and Done. Record ownership before starting. Use the notes column for blockers, verification, and handoffs. See [workstreams](workstreams.md) for assignment and [stories](stories.md) for acceptance criteria.

| Story | Workstream | Owner | Status | Notes |
| --- | --- | --- | --- | --- |
| IL-001 | `runtime` | model_config | Done | `feat/mvp-model-config` at `942fe70`. Configuration tests passed. See runtime handoff below. |
| IL-002 | `api` | api_contracts | Done | `feat/mvp-api-contracts` at `f29d707`. Draft contracts and fixtures verified. See serving handoff below. |
| IL-003 | `runtime` | Unassigned | Planned | |
| IL-004 | `api` | Unassigned | Planned | |
| IL-005 | `api` | Unassigned | Planned | |
| IL-006 | `api` | Unassigned | Planned | |
| IL-007 | `scheduler` | Unassigned | Planned | |
| IL-008 | `scheduler` | Unassigned | Planned | |
| IL-009 | `measurement` | Unassigned | Planned | |
| IL-010 | `measurement` | Unassigned | Planned | |
| IL-011 | `measurement` | Unassigned | Planned | Requires M2 Max access for the baseline run. |
| IL-012 | `api` | Unassigned | Planned | Hosted verification becomes available after the repository has a remote. |
| IL-013 | `api` | Unassigned | Planned | Final MVP verification. |

## Handoffs

### IL-001 to model execution

`feat/mvp-model-config` (`942fe70`) adds the TOML parser, an example profile, tests, the configuration guide, and decision record 0002. The parser returns a typed Hub or local checkpoint source, an explicit device, and `trust_remote_code=False`. Relative checkpoint paths are interpreted from the profile's location.

IL-003 can build on `load_config(path)`. At startup, the runtime should check device availability and checkpoint compatibility, pass the remote-code setting to both loaders, and report the resolved model identity and context window. Pin and verify the two public example checkpoints in IL-003. The example in IL-001 uses a placeholder. All 16 configuration tests passed without loading a model or checking GPU availability.

### IL-002 to API, runtime, scheduler, and measurement

`feat/mvp-api-contracts` (`f29d707`) adds the HTTP draft in `docs/api-contract.md`, internal interfaces in `developer-roadmap/contracts/serving.md`, decision record 0003, a Python package scaffold, a deterministic fake backend, and HTTP fixtures.

- **API (IL-004–IL-006).** Implement the documented model, health, and completions endpoints. Verify JSON and SSE against the OpenAI Python SDK once the HTTP server can run.
- **Runtime and scheduler (IL-003, IL-007, IL-008).** Build against `Backend`, `ModelInfo`, and `Scheduler` in `src/inference_lab/contracts.py`. Use the fake backend to verify queued cancellation and preserve worker capacity until active inference actually exits.
- **Measurement (IL-009, IL-010).** Use the recorder ownership table and HTTP fixtures. Request `stream_options.include_usage` for final server-reported token counts, and treat missing usage on interrupted streams as unavailable.

The branches build on the same initial documentation commit and are available in separate local worktrees. A temporary combined checkout passed all 23 unit tests and Markdown link checks. The HTTP server, SDK integration tests, and real-model or device verification remain planned in their respective stories.
