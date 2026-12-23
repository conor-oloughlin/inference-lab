# Inference Lab

A cross-platform inference serving and benchmarking project for open-weight models.

The planned platform will expose a configurable model through an HTTP API, stream generated text, and measure serving performance across hardware environments.

## Project status

The [local server](docs/getting-started.md) loads a model and serves JSON text completions, discovery, and health checks. Streaming and benchmarks are planned.

## Documentation

- [Project overview](docs/overview.md)
- [Getting started](docs/getting-started.md)
- [Developer roadmap](developer-roadmap/README.md)
- [Agent guide](AGENTS.md)

## Initial direction

Start on Apple Silicon with PyTorch MPS and a small causal language model. Design for CPU and NVIDIA CUDA support, with cloud deployment and additional serving backends planned for later.
