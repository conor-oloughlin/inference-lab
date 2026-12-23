# Model configuration

Inference Lab's configuration parser reads a TOML profile for one causal language model. It validates configuration without loading model artifacts or checking device availability. Serving and hardware checks are planned separately.

Copy the [example profile](../configs/model.example.toml) and replace the placeholder with a model you intend to load. Choose exactly one checkpoint source.

## Hugging Face checkpoint

```toml
[model]
id = "organization/model"
device = "mps"
# revision = "commit-sha"
```

Set `id` to a Hugging Face repository ID. If you set `revision`, the runtime will use it to select the remote revision. Pin a commit when you want others to reproduce a run.

## Local checkpoint

```toml
[model]
path = "checkpoints/my-model"
device = "cpu"
```

Use an absolute path or one relative to the directory containing the profile. Omit `revision` for local checkpoints.

For both sources, set `device` to `cpu` or `mps`. Omit `trust_remote_code` or set it to `false`. The MVP profile does not permit repository-supplied model code.

## Runtime handoff

Call `inference_lab.config.load_config(path)` to get a `ModelConfig`. The `source` is either a `HubCheckpoint` carrying a model ID and optional revision, or a `LocalCheckpoint` carrying an absolute path. Catch `ConfigError` and show its message when a profile is invalid.

The runtime uses the configured source and device to load the checkpoint. Resolve remote IDs through the Hub so a similarly named local directory cannot select a different model. Pass `config.trust_remote_code` to the model and tokenizer loaders. Verify artifact compatibility and device availability before reporting readiness. Public model alias and the loaded model's context window are reported by server startup.
