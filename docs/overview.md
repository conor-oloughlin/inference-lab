# Overview

Inference Lab is intended to serve configurable open-weight language models and help developers compare inference performance.

The [local server](getting-started.md) loads one configured model, starts a bounded inference scheduler, and exposes liveness, readiness, model discovery, JSON and streaming text completions, and Prometheus metrics. The [benchmark CLI](benchmarks.md) measures streaming performance and saves comparable runs as JSON.
