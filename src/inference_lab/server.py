"""Command-line entry point for the local inference API."""

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from inference_lab.metrics import ServingMetrics
from inference_lab.scheduler import InferenceScheduler, SchedulerLimits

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


@dataclass(frozen=True, slots=True)
class ServerOptions:
    bind: BindOptions
    model_config: Path | None
    limits: SchedulerLimits


def _add_bind_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--host", default=DEFAULT_HOST, help="Address or hostname to bind.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port to listen on.")


def parse_bind_options(argv: Sequence[str] | None = None) -> BindOptions:
    parser = argparse.ArgumentParser(description="Run the local Inference Lab HTTP probes.")
    _add_bind_arguments(parser)
    args = parser.parse_args(argv)
    try:
        return BindOptions(host=args.host, port=args.port)
    except ValueError as error:
        parser.error(str(error))


def parse_server_options(argv: Sequence[str] | None = None) -> ServerOptions:
    parser = argparse.ArgumentParser(description="Run the local Inference Lab server.")
    _add_bind_arguments(parser)
    defaults = SchedulerLimits()
    parser.add_argument("--model-config", type=Path, help="TOML profile for the model to serve.")
    parser.add_argument(
        "--queue-capacity", type=int, default=defaults.queue_capacity,
        help="Maximum waiting requests, excluding the active slot (default: %(default)s).",
    )
    parser.add_argument(
        "--max-prompt-tokens", type=int, default=defaults.max_prompt_tokens,
        help="Maximum input tokens per prompt (default: %(default)s).",
    )
    parser.add_argument(
        "--max-output-tokens", type=int, default=defaults.max_output_tokens,
        help="Maximum requested output tokens (default: %(default)s).",
    )
    args = parser.parse_args(argv)
    try:
        return ServerOptions(
            bind=BindOptions(host=args.host, port=args.port),
            model_config=args.model_config,
            limits=SchedulerLimits(args.queue_capacity, args.max_prompt_tokens, args.max_output_tokens),
        )
    except ValueError as error:
        parser.error(str(error))


def main(argv: Sequence[str] | None = None) -> None:
    options = parse_server_options(argv)
    import uvicorn

    from inference_lab.api import ServingResources, create_app
    from inference_lab.config import load_config
    from inference_lab.runtime import load_backend

    metrics = ServingMetrics()

    def initialize(profile: Path) -> ServingResources:
        scheduler = InferenceScheduler(load_backend(load_config(profile)), options.limits, metrics=metrics)
        return ServingResources(
            model_info=scheduler.model_info,
            worker_available=scheduler.available,
            close=scheduler.close,
            scheduler=scheduler,
        )

    initializer = partial(initialize, options.model_config) if options.model_config is not None else None
    uvicorn.run(create_app(initializer, metrics=metrics), host=options.bind.host, port=options.bind.port, workers=1)


if __name__ == "__main__":
    main()
