"""Command-line entry point for the local inference API."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8000


@dataclass(frozen=True, slots=True)
class BindOptions:
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT

    def __post_init__(self) -> None:
        if not self.host or any(character.isspace() for character in self.host):
            raise ValueError("Host must be a non-empty address or hostname without spaces.")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("Port must be between 1 and 65535.")


def parse_bind_options(argv: Sequence[str] | None = None) -> BindOptions:
    parser = argparse.ArgumentParser(description="Run the local Inference Lab HTTP probes.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Address or hostname to bind.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port to listen on.")
    args = parser.parse_args(argv)
    try:
        return BindOptions(host=args.host, port=args.port)
    except ValueError as error:
        parser.error(str(error))


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_bind_options(argv)
    import uvicorn

    from inference_lab.api import create_app

    uvicorn.run(create_app(), host=options.host, port=options.port, workers=1)


if __name__ == "__main__":
    main()
