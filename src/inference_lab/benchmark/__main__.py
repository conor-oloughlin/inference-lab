"""Benchmark a fixed workload against an Inference Lab streaming endpoint."""

import argparse
import asyncio
import math
import sys
from pathlib import Path

import httpx

from .inputs import BenchmarkInputError, Workload, load_serving_metadata, load_workload
from .report import build_report, write_report
from .runner import Phase, run_benchmark


async def _measure(args: argparse.Namespace, endpoint: httpx.URL, workload: Workload) -> tuple[Phase, Phase]:
    limits = httpx.Limits(max_connections=args.concurrency, max_keepalive_connections=args.concurrency)
    async with httpx.AsyncClient(timeout=None, limits=limits) as client:
        return await run_benchmark(
            client, endpoint, args.model, workload, args.concurrency, args.warmup_requests, args.timeout_seconds,
            server_metrics=args.server_metrics,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="Full HTTP(S) completions URL.")
    parser.add_argument("--model", required=True, help="Public alias of the loaded model.")
    parser.add_argument("--workload", required=True, type=Path, help="Path to the workload JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Path for the benchmark export.")
    parser.add_argument("--concurrency", type=int, default=1, help="Maximum in-flight requests (default 1).")
    parser.add_argument("--warmup-requests", type=int, default=2, help="Requests before measurement (default 2).")
    parser.add_argument("--timeout-seconds", type=float, default=130.0, help="Per-request deadline (default 130).")
    parser.add_argument("--server-metrics", action="store_true",
                        help="Measure scheduler counters on an isolated Inference Lab server.")
    parser.add_argument("--metadata", type=Path, help="Path to optional serving metadata JSON.")
    args = parser.parse_args(argv)

    try:
        endpoint = httpx.URL(args.endpoint)
    except httpx.InvalidURL:
        parser.error("--endpoint must be a valid HTTP(S) URL.")
    if endpoint.scheme not in ("http", "https") or not endpoint.host or endpoint.userinfo or endpoint.fragment:
        parser.error("--endpoint must be an HTTP(S) URL with a host and without credentials or a fragment.")
    if not args.model.strip():
        parser.error("--model must contain text.")
    if args.concurrency < 1:
        parser.error("--concurrency must be positive.")
    if args.warmup_requests < 0:
        parser.error("--warmup-requests must be nonnegative.")
    if not math.isfinite(args.timeout_seconds) or args.timeout_seconds <= 0:
        parser.error("--timeout-seconds must be finite and positive.")

    try:
        output = args.output.resolve()
        if output == args.workload.resolve() or (args.metadata is not None and output == args.metadata.resolve()):
            parser.error("--output must differ from the workload and metadata paths.")
        workload = load_workload(args.workload)
        metadata = load_serving_metadata(args.metadata)
        warmup, measurement = asyncio.run(_measure(args, endpoint, workload))
        report = build_report(
            args.model, workload, metadata, args.concurrency, args.timeout_seconds, warmup, measurement,
        )
        write_report(args.output, report)
    except (BenchmarkInputError, OSError) as error:
        print(f"Benchmark failed. {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Benchmark interrupted.", file=sys.stderr)
        return 130

    print(f"Wrote benchmark export to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
