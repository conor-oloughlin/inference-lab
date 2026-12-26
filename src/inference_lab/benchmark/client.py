"""Measure one streamed completion using the public HTTP contract."""

import asyncio
import codecs
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from enum import StrEnum
from time import monotonic

import httpx


class Outcome(StrEnum):
    SUCCESS = "success"
    REJECTED = "rejected"
    TIMEOUT = "timeout"
    FAILED = "failed"


@dataclass(frozen=True)
class RequestResult:
    outcome: Outcome
    latency_seconds: float | None = None
    first_content_seconds: float | None = None
    completion_tokens: int | None = None


_HTTP_OUTCOMES = {429: Outcome.REJECTED, 504: Outcome.TIMEOUT}
_ERROR_OUTCOMES = {"queue_full": Outcome.REJECTED, "request_timeout": Outcome.TIMEOUT}


def _error_outcome(body: object) -> Outcome:
    if isinstance(body, dict) and isinstance(body.get("error"), dict):
        code = body["error"].get("code")
        if isinstance(code, str):
            return _ERROR_OUTCOMES.get(code, Outcome.FAILED)
    return Outcome.FAILED


async def _sse_lines(response: httpx.Response) -> AsyncIterator[str]:
    """Split only on CR, LF and CRLF. Unicode separators are legal JSON content."""
    decoder = codecs.getincrementaldecoder("utf-8-sig")()
    partial = ""
    after_cr = False
    async for chunk in response.aiter_bytes():
        text = decoder.decode(chunk)
        if not text:
            continue
        if after_cr:
            text = text.removeprefix("\n")
        after_cr = text.endswith("\r")
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        lines[0] = partial + lines[0]
        partial = lines.pop()
        for line in lines:
            yield line
    decoder.decode(b"", final=True)


async def _sse_data(response: httpx.Response) -> AsyncIterator[str]:
    parts = []
    async for line in _sse_lines(response):
        if not line:
            if parts:
                yield "\n".join(parts)
                parts.clear()
            continue
        field, _, value = line.partition(":")
        if field == "data":
            parts.append(value.removeprefix(" "))


def _completion_tokens(usage: object) -> int | None:
    value = usage.get("completion_tokens") if isinstance(usage, dict) else None
    return value if type(value) is int and value >= 0 else None


async def _read_completion(
    response: httpx.Response, started: float, clock: Callable[[], float],
) -> RequestResult:
    finished = False
    first_content = None
    completion_tokens = None
    async for data in _sse_data(response):
        if data == "[DONE]":
            if not finished:
                break
            return RequestResult(Outcome.SUCCESS, clock() - started, first_content, completion_tokens)

        body = json.loads(data)
        if not isinstance(body, dict):
            break
        if "error" in body:
            return RequestResult(_error_outcome(body))
        choices = body.get("choices")
        if choices == [] and finished:
            completion_tokens = _completion_tokens(body.get("usage"))
            continue
        if finished or not isinstance(choices, list) or len(choices) != 1:
            break
        choice = choices[0]
        if not isinstance(choice, dict) or not isinstance(choice.get("text"), str):
            break
        text, reason = choice["text"], choice.get("finish_reason")
        if reason is not None:
            if reason not in ("stop", "length") or text:
                break
            finished = True
        elif text and first_content is None:
            first_content = clock() - started

    return RequestResult(Outcome.FAILED)


async def measure_request(
    client: httpx.AsyncClient,
    endpoint: httpx.URL,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout_seconds: float,
    *,
    clock: Callable[[], float] = monotonic,
) -> RequestResult:
    """Measure from request dispatch through the first text and the final SSE marker."""
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    started = clock()
    try:
        # Bound the entire stream even while the server continues sending data.
        async with asyncio.timeout(timeout_seconds), client.stream(
            "POST", endpoint, json=payload,
        ) as response:
            if response.status_code in _HTTP_OUTCOMES:
                return RequestResult(_HTTP_OUTCOMES[response.status_code])
            content_type = response.headers.get("content-type", "").split(";", 1)[0].strip().lower()
            if not response.is_success and content_type == "application/json":
                await response.aread()
                return RequestResult(_error_outcome(response.json()))
            if not response.is_success or content_type != "text/event-stream":
                return RequestResult(Outcome.FAILED)
            return await _read_completion(response, started, clock)
    except (TimeoutError, httpx.TimeoutException):
        return RequestResult(Outcome.TIMEOUT)
    except (httpx.RequestError, json.JSONDecodeError, UnicodeError):
        return RequestResult(Outcome.FAILED)
