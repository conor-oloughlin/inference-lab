"""Serve the built lab with a deterministic backend for browser smoke tests."""

import uvicorn
from completion_fixtures import completion_app
from fake_backend import FakeBackend

if __name__ == "__main__":
    uvicorn.run(completion_app(FakeBackend()), host="127.0.0.1", port=8765)
