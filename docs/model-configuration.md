# Model configuration

Inference Lab reads a TOML profile for one decoder-only causal model. Use a Hugging Face repository or a local checkpoint with Transformers-compatible model, tokenizer, and safetensors files.

## Run a local completion

Install the base package and optional runtime dependencies in the same Python environment.

```bash
python -m pip install -e . -r requirements/runtime.txt
python -m inference_lab.smoke configs/smollm2-135m.toml --device cpu
```

Both reference profiles select MPS by default. Omit `--device cpu` to try MPS on an Apple Silicon Mac with an MPS-enabled PyTorch installation. The command fails with an actionable message when MPS is unavailable. It prints the completion and its token usage, effective device, precision, and resolved revision. Use `--json` for machine-readable output.

Run the command with [SmolLM2-135M-Instruct](../configs/smollm2-135m.toml) or [Qwen2.5-0.5B-Instruct](../configs/qwen2.5-0.5b.toml) to select the other model. The profiles pin both revisions. The first Hub load uses the network to cache model and tokenizer artifacts. Set `HF_HOME` to choose a cache location or set `HF_HUB_OFFLINE=1` to use an already-cached revision without network access. Both profiles have passed CPU and Apple M2 Max MPS generation checks. [Quickstart verification](../developer-roadmap/handoffs/il-013-quickstart.md)

## Profile fields

| Field | Behavior |
| --- | --- |
| `id` | Hugging Face model ID. Set exactly one of `id` and `path`. |
| `path` | Local checkpoint directory. Use an absolute path or one relative to the profile file. |
| `revision` | Optional Hugging Face revision. Pin a full commit for repeatable runs. Local profiles omit this field. |
| `device` | Required execution device, either `cpu` or `mps`. |
| `alias` | Optional public model identifier. Defaults to the repository ID for Hub models and `local-model` for local checkpoints. |
| `precision` | Defaults to `auto`, which uses float32 on CPU and float16 on MPS. Explicit options are `float32` and, on MPS, `float16`. |
| `max_context_tokens` | Optional positive context cap. The actual limit is the smaller of the cap and the supported checkpoint window. |
| `trust_remote_code` | Omit this field or set it to `false`. Repository-supplied code stays disabled. |

For a local checkpoint, a profile might look like this.

```toml
[model]
path = "checkpoints/my-model"
device = "cpu"
alias = "my-local-model"
max_context_tokens = 2048
```

The smoke command uses greedy decoding of the raw prompt. It counts the exact prompt IDs sent to the model and the IDs the model generates, including a generated end-of-sequence token. A text chunk can contain no text while the tokenizer buffers a partial word, and several tokens can contribute to one visible chunk. The configured context window includes the input and the requested new-token budget.

## Runtime entry point

`inference_lab.runtime.load_backend(config)` initializes the tokenizer and model from the same checkpoint before returning the backend. For a Hub checkpoint it also reports the resolved commit. Catch `ConfigError` or `ModelLoadError` to report startup failures. The backend returns the effective model identity through `model_info`. Pass the profile to the local server with `--model-config`. Add `--device cpu` or `--device mps` to override its device for that launch. [Server quickstart](getting-started.md#choose-a-model-or-device)
