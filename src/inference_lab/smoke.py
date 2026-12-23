"""Generate one real completion from an operator model profile."""

import argparse
import json
import sys
from dataclasses import asdict, replace
from importlib.metadata import version
from threading import Event

from inference_lab.config import ConfigError, Device, load_config
from inference_lab.contracts import GenerationError, GenerationFinished, TextDelta
from inference_lab.runtime import ModelLoadError, load_backend

DEFAULT_PROMPT = "The capital of France is"
DEFAULT_MAX_TOKENS = 16


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", help="Path to a TOML model profile.")
    parser.add_argument("--device", choices=list(Device), type=Device, help="Override the profile device.")
    parser.add_argument("--prompt", default=DEFAULT_PROMPT)
    parser.add_argument("--max-tokens", default=DEFAULT_MAX_TOKENS, type=int)
    parser.add_argument("--json", action="store_true", help="Print output and run metadata as JSON.")
    args = parser.parse_args(argv)
    if args.max_tokens < 1:
        parser.error("--max-tokens must be positive.")
    if not args.prompt.strip():
        parser.error("--prompt must contain text.")

    try:
        config = load_config(args.profile)
        if args.device is not None:
            config = replace(config, device=args.device)
        backend = load_backend(config)
        cancelled = Event()
        parts = []
        finished = None
        try:
            model_info = backend.model_info
            prepared = backend.prepare(args.prompt)
            stream = backend.generate(prepared, args.max_tokens, cancelled)
            try:
                for event in stream:
                    if isinstance(event, TextDelta):
                        parts.append(event.text)
                    elif isinstance(event, GenerationFinished):
                        finished = event
            finally:
                cancelled.set()
                close_stream = getattr(stream, "close", None)
                if close_stream is not None:
                    close_stream()
        finally:
            backend.close()
    except (ConfigError, ModelLoadError, GenerationError) as error:
        print(f"Inference smoke failed: {error}", file=sys.stderr)
        return 1

    text = "".join(parts)
    if finished is None or not text.strip():
        print("Inference smoke produced no non-empty completion.", file=sys.stderr)
        return 1

    result = {
        "model": asdict(model_info),
        "text": text,
        "finish_reason": finished.reason,
        "usage": asdict(finished.usage) | {"total_tokens": finished.usage.total_tokens},
        "versions": {name: version(name) for name in ("torch", "transformers")},
    }
    if args.json:
        print(json.dumps(result, ensure_ascii=False))
    else:
        print(text)
        print(json.dumps({key: value for key, value in result.items() if key != "text"}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
