# Inference Lab

A cross-platform inference serving and benchmarking project for open-weight models.

The planned platform will expose a configurable model through an HTTP API, stream generated text, and measure serving performance across hardware environments.

## Project status

The [local server](docs/getting-started.md) loads a model and serves JSON and streaming text completions, discovery, and health checks. The [benchmark CLI](docs/benchmarks.md) measures streaming performance and exports comparable runs. The [Performance Lab](docs/getting-started.md#open-the-performance-lab) shows live metrics and compares those exports in the browser.

## Documentation

- [Project overview](docs/overview.md)
- [Getting started](docs/getting-started.md)
- [Developer roadmap](developer-roadmap/README.md)
- [Agent guide](AGENTS.md)

## Initial direction

Start on Apple Silicon with PyTorch MPS and a small causal language model. Design for CPU and NVIDIA CUDA support, with cloud deployment and additional serving backends planned for later.
