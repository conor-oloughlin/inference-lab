# 0002 — Use TOML for operator model profiles

**Status** Proposed

## Context

Inference Lab needs a repeatable way to choose one model and device at startup. Configuration has to distinguish local and remote checkpoints and allow reviewers to reproduce a remote model revision.

## Decision

Use a TOML profile with a required `[model]` table. Require one source, an optional revision for Hub checkpoints, and an explicit device. Local paths are relative to the profile when given as relative paths. The parser provides a typed checkpoint source to the runtime and disables repository-supplied model code.

## Alternatives

YAML can express the same settings and would add a parser dependency. CLI flags could handle a single run, and users would need to preserve the invocation outside the repository to share a profile.

## Consequences

Python 3.11 can parse profiles with its standard library, so configuration tests need no inference dependencies or model download. The configuration format is independent of the runtime and HTTP contract. Model existence, artifact compatibility, and device availability are checked during startup. Later work can extend the profile by adding documented settings and validation.

See the [model configuration guide](../../docs/model-configuration.md) for the schema and runtime handoff.
