"""Observe completion outcomes at the ASGI response boundary."""

import asyncio
from time import monotonic

from fastapi.routing import APIRoute
from starlette.requests import ClientDisconnect
from starlette.types import Message, Receive, Scope, Send

from inference_lab.contracts import Failure, RequestOutcome

FAILURE_OUTCOMES: dict[Failure, RequestOutcome] = {
    Failure.NOT_READY: "not_ready",
    Failure.OVERLOADED: "overloaded",
    Failure.TOKEN_LIMIT: "invalid",
    Failure.TIMEOUT: "timeout",
    Failure.CANCELLED: "cancelled",
    Failure.BACKEND: "backend_error",
}


class CompletionMetricsRoute(APIRoute):
    """Measure the entire response, including errors after SSE headers."""

    async def handle(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["method"] != "POST":
            await super().handle(scope, receive, send)
            return

        metrics = scope["app"].state.metrics
        state = scope.setdefault("state", {})
        started = monotonic()
        finished = False

        def finish(outcome: RequestOutcome) -> None:
            nonlocal finished
            if not finished:
                finished = True
                metrics.record_request(outcome, monotonic() - started)

        async def observe_receive() -> Message:
            message = await receive()
            if message["type"] == "http.disconnect":
                finish("cancelled")
            return message

        async def observe_send(message: Message) -> None:
            try:
                await send(message)
            except OSError:
                finish("cancelled")
                raise
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                # Record at the write boundary so later transport cleanup cannot change the outcome.
                finish(state.get("completion_outcome", "success"))

        try:
            await super().handle(scope, observe_receive, observe_send)
        except (asyncio.CancelledError, ClientDisconnect):
            finish("cancelled")
            raise
        finally:
            finish("backend_error")
