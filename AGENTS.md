# Agent guide

## Project context

Inference Lab is an open-source inference serving and benchmarking project for configurable open-weight models. The intended first development environment is Apple Silicon using PyTorch MPS. The design should also accommodate CPU, NVIDIA CUDA (including Windows through WSL), and a future cloud GPU deployment.

The initial direction includes a REST API, streaming generation, bounded request scheduling, metrics, and reproducible benchmarks. Start with one loaded model per server instance. Keep model selection configurable and isolate backend-specific code so a future serving engine can be integrated. Consult the roadmap and decision records for the current scope before implementing features.

## Working in this repository

- Read this guide and the relevant roadmap items and decision records before changing code. Inspect existing code and tests before choosing an approach.
- Keep changes focused on the assigned story. Prefer clear names, small functions, explicit interfaces, and straightforward implementations. Avoid introducing dependencies without a concrete need.
- Separate API concerns, scheduling, model execution, configuration, and observability. Keep hardware-specific behavior behind backend interfaces. Keep tests and documentation close to the behavior they describe.
- Write comments in natural language to explain why a decision was made, especially when a constraint or tradeoff is surprising. Avoid comments that merely repeat the code. Document public interfaces and important failure modes.
- Add or update accompanying tests for behavior changes. Cover normal paths, boundaries, and failures. Use deterministic fake inference backends for fast tests; keep real-model and hardware tests separately marked so routine CI can run without a GPU or model downloads.
- Keep blocking model work off the API event loop. Bound queues and generation limits, handle client disconnects, and avoid logging prompts or generated content by default.
- Run relevant tests and checks when available. Report what ran and any limitations. Do not claim hardware support was verified unless it was tested on that hardware.
- Preserve unrelated changes. Do not commit, push, or change remotes unless requested.

## Python module organization

- Give substantial classes and distinct responsibilities their own modules. Group small, closely related dataclasses, enums, and protocols when they share a purpose.
- Organize packages around responsibilities. Avoid unnecessary nesting and arbitrary file-length limits. Split modules when their responsibilities diverge.
- Keep package exports deliberate with explicit public imports and avoid circular dependencies. Preserve documented public interfaces during refactoring.
- Organize tests around the behaviors they verify and share deterministic fixtures where useful.

## Coordinating work

The `developer-roadmap/` directory is the shared internal workspace. Use `requirements.md` for requirements, `stories.md` for actionable stories, and `progress.md` for current ownership and status. Record meaningful design decisions and their rationale in `decisions/`.

When joining a workstream in a new chat, start with the [workstream pickup guide](developer-roadmap/workstream-pickup.md). Check current branches and PRs before choosing the next eligible story.

Before starting a story, check its status and dependencies. Record the story ID, owner or agent identifier, and status in the progress file. Coordinate overlapping edits before working on the same files. Update progress when work starts, is blocked, or finishes. Include verification and remaining work when handing off. Keep status updates concise and avoid marking work complete until acceptance criteria are met.

## Documentation

The `docs/` directory contains externally facing documentation for users and contributors learning to run the project. Keep it accurate about implemented behavior and clearly label planned capabilities. Update usage instructions and examples alongside changes to public behavior.

Use `developer-roadmap/` for internal planning and design rationale. Add numbered decision records in `developer-roadmap/decisions/` with context, the decision, alternatives, and consequences. When a decision changes, preserve the old record and link its replacement. Keep the root README concise and link to detailed documentation.
