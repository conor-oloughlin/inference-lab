# Inference Lab

A cross-platform inference serving and benchmarking project for open-weight models.

## Quickstart

In a macOS or Linux terminal with Git, Python 3.11+, and Node.js 22.12+ with npm, run these commands.

```sh
git clone https://github.com/conor-oloughlin/inference-lab.git
cd inference-lab
./scripts/setup.sh
./scripts/start.sh
```

Open [Performance Lab](http://127.0.0.1:8000/lab) in your browser. The first start downloads the SmolLM2 model. Leave the server running and follow the [getting started guide](docs/getting-started.md) to send a prompt, switch models, and compare benchmark runs.

Try iteration-level scheduling on the same server with `./scripts/start.sh --scheduler continuous`. The worker batches active streams, processes long prompts in chunks and reuses per-sequence KV slots. See [scheduling and verification](docs/getting-started.md#choose-a-scheduler) and the [benchmark options](docs/benchmarks.md#scheduler-measurements).

## Documentation

- [Project overview](docs/overview.md)
- [Getting started](docs/getting-started.md)
- [Developer roadmap](developer-roadmap/README.md)
- [Agent guide](AGENTS.md)

## Initial direction

Start on Apple Silicon with PyTorch MPS and a small causal language model. Design for CPU and NVIDIA CUDA support, with cloud deployment and additional serving backends planned for later.
