# Getting started

## Start the local probe server

From the repository root, install the API extras in a Python 3.11 or newer environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[api]'
python -m inference_lab.server
```

The server binds to `127.0.0.1:8000` by default. To use a different port, run `python -m inference_lab.server --port 9000`. Use `--host` to set the bind address.

```bash
curl -i http://127.0.0.1:8000/health/live
curl -i http://127.0.0.1:8000/health/ready
curl -i http://127.0.0.1:8000/v1/models
```

This entry point runs the probes without a model or worker. Liveness returns HTTP 200. Readiness and model discovery return HTTP 503 until a backend and worker are wired into startup. See the [HTTP API contract](api-contract.md) for the response shapes and planned endpoints.

## Run the API tests

```bash
python -m pip install -e '.[api,api-test]'
PYTHONPATH=src python -m unittest discover -s tests
```

The test app uses a fake initializer and does not download a model or require a GPU. The base suite skips HTTP probe tests when the API test dependencies are absent.
