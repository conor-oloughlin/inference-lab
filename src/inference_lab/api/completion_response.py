"""Deliver scheduled completions and watch the connection through the final write."""

import asyncio
import json
from collections.abc import AsyncIterator

from fastapi.responses import JSONResponse, Response
from starlette.requests import ClientDisconnect
from starlette.types import Message, Receive, Scope, Send

from inference_lab.contracts import (
    Failure, GenerationError, GenerationEvent, ScheduledGeneration, TextDelta, Usage,
)

from .completion_metrics import FAILURE_OUTCOMES
from .errors import GENERATION_ERRORS


def _choice(text: str, reason: str | None) -> dict:
    return {"text": text, "index": 0, "logprobs": None, "finish_reason": reason}


def _usage(usage: Usage) -> dict:
    return {
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens,
    }


async def _send_event(send: Send, payload: dict, *, final: bool = False) -> None:
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    await send({"type": "http.response.body", "body": b"data: " + data + b"\n\n", "more_body": not final})


async def _wait_for_disconnect(receive: Receive) -> None:
    while (await receive())["type"] != "http.disconnect":
        pass


class CompletionResponse(Response):
    """Own the handle while sending either a JSON completion or an SSE stream."""

    def __init__(
        self, handle: ScheduledGeneration, request_id: str, created: int, model: str,
        *, stream: bool, include_usage: bool,
    ) -> None:
        super().__init__()
        self._handle = handle
        self._metadata = {"id": request_id, "object": "text_completion", "created": created, "model": model}
        self._stream = stream
        self._include_usage = include_usage

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def send_to_client(message: Message) -> None:
            try:
                await send(message)
            except OSError as error:
                # Some servers report a closed connection on send before receive wakes up.
                raise ClientDisconnect() from error

        try:
            async with asyncio.TaskGroup() as tasks:
                # The request body has been read. One listener covers both the wait
                # for the first event and any later pause between chunks.
                writing = tasks.create_task(self._write(scope, receive, send_to_client))
                disconnect = tasks.create_task(_wait_for_disconnect(receive))
                done, pending = await asyncio.wait((writing, disconnect), return_when=asyncio.FIRST_COMPLETED)
                if disconnect in done:
                    self._handle.cancel()
                for task in pending:
                    task.cancel()
        finally:
            # A handle can be admitted even if the writer never begins iteration.
            self._handle.cancel()

    async def _write(self, scope: Scope, receive: Receive, send: Send) -> None:
        events = aiter(self._handle)
        try:
            try:
                if self._stream:
                    await self._write_stream(events, scope, send)
                else:
                    response = await self._collect(events)
                    await response(scope, receive, send)
            except GenerationError as error:
                scope["state"]["completion_outcome"] = FAILURE_OUTCOMES[error.failure]
                await GENERATION_ERRORS[error.failure].response()(scope, receive, send)
        except ClientDisconnect:
            self._handle.cancel()
        finally:
            close = getattr(events, "aclose", None)
            if close is not None:
                await close()

    async def _collect(self, events: AsyncIterator[GenerationEvent]) -> JSONResponse:
        pieces: list[str] = []
        async for event in events:
            if isinstance(event, TextDelta):
                pieces.append(event.text)
            else:
                return JSONResponse({
                    **self._metadata,
                    "choices": [_choice("".join(pieces), event.reason)],
                    "usage": _usage(event.usage),
                })
        raise GenerationError(Failure.BACKEND)

    def _chunk(self, text: str, reason: str | None = None) -> dict:
        chunk = {**self._metadata, "choices": [_choice(text, reason)]}
        if self._include_usage:
            chunk["usage"] = None
        return chunk

    async def _write_stream(self, events: AsyncIterator[GenerationEvent], scope: Scope, send: Send) -> None:
        started = False
        try:
            async for event in events:
                if isinstance(event, TextDelta) and not event.text:
                    continue
                if not started:
                    await send({
                        "type": "http.response.start", "status": 200,
                        "headers": [(b"content-type", b"text/event-stream")],
                    })
                    started = True
                if isinstance(event, TextDelta):
                    await _send_event(send, self._chunk(event.text))
                    continue

                await _send_event(send, self._chunk("", event.reason))
                if self._include_usage:
                    await _send_event(send, {**self._metadata, "choices": [], "usage": _usage(event.usage)})
                await send({"type": "http.response.body", "body": b"data: [DONE]\n\n", "more_body": False})
                return
            raise GenerationError(Failure.BACKEND)
        except GenerationError as error:
            if not started:
                raise
            scope["state"]["completion_outcome"] = FAILURE_OUTCOMES[error.failure]
            await _send_event(send, GENERATION_ERRORS[error.failure].body(), final=True)
