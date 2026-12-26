"""Validate and admit legacy text completions."""

import json
from dataclasses import dataclass
from time import monotonic, time
from uuid import uuid4

from fastapi import APIRouter, Request
from fastapi.responses import Response

from inference_lab.contracts import GenerationError, GenerationRequest

from .completion_metrics import FAILURE_OUTCOMES, CompletionMetricsRoute
from .completion_response import CompletionResponse
from .errors import GENERATION_ERRORS, INVALID_REQUEST, MODEL_NOT_FOUND, MODEL_NOT_READY, TOO_LARGE

DEFAULT_REQUEST_TIMEOUT_SECONDS = 120
_ALLOWED_FIELDS = {"model", "prompt", "max_tokens", "stream", "stream_options"}
router = APIRouter(route_class=CompletionMetricsRoute)


class InvalidCompletion(ValueError):
    def __init__(self, param: str | None = None) -> None:
        super().__init__()
        self.param = param


@dataclass(frozen=True, slots=True)
class CompletionInput:
    model: str
    prompt: str
    max_tokens: int
    stream: bool
    include_usage: bool


class BodyTooLarge(Exception):
    """The request exceeded the byte budget before JSON decoding."""


async def _parse_input(request: Request) -> CompletionInput:
    try:
        limit = request.app.state.max_request_bytes
        if int(request.headers.get("content-length", "0")) > limit:
            raise BodyTooLarge()
        raw = bytearray()
        async for chunk in request.stream():
            if len(raw) + len(chunk) > limit:
                raise BodyTooLarge()
            raw.extend(chunk)
        body = json.loads(raw)
    except (ValueError, RecursionError) as error:
        raise InvalidCompletion() from error

    if not isinstance(body, dict):
        raise InvalidCompletion()
    if body.keys() - _ALLOWED_FIELDS:
        raise InvalidCompletion()
    stream = body.get("stream", False)
    if type(stream) is not bool:
        raise InvalidCompletion("stream")

    include_usage = False
    if "stream_options" in body:
        options = body["stream_options"]
        if not stream or not isinstance(options, dict) or options.keys() - {"include_usage"}:
            raise InvalidCompletion("stream_options")
        include_usage = options.get("include_usage", False)
        if type(include_usage) is not bool:
            raise InvalidCompletion("stream_options")

    model = body.get("model")
    prompt = body.get("prompt")
    max_tokens = body.get("max_tokens")
    if not isinstance(model, str) or not model:
        raise InvalidCompletion("model")
    if not isinstance(prompt, str) or not prompt:
        raise InvalidCompletion("prompt")
    if type(max_tokens) is not int or max_tokens < 1:
        raise InvalidCompletion("max_tokens")
    return CompletionInput(model, prompt, max_tokens, stream, include_usage)


@router.post("/v1/completions", responses={200: {"content": {"text/event-stream": {}}}})
async def completions(request: Request) -> Response:
    try:
        inputs = await _parse_input(request)
    except BodyTooLarge:
        request.state.completion_outcome = "invalid"
        return TOO_LARGE.response()
    except InvalidCompletion as error:
        request.state.completion_outcome = "invalid"
        return INVALID_REQUEST.response(error.param)

    snapshot = request.app.state.serving.snapshot
    model, scheduler = snapshot.ready_model, snapshot.scheduler
    if model is None or scheduler is None:
        request.state.completion_outcome = "not_ready"
        return MODEL_NOT_READY.response()
    if inputs.model != model.info.alias:
        request.state.completion_outcome = "model_not_found"
        return MODEL_NOT_FOUND.response("model")

    request_id = f"cmpl_{uuid4().hex}"
    created = int(time())
    try:
        handle = scheduler.submit(GenerationRequest(
            request_id, inputs.prompt, inputs.max_tokens, monotonic() + DEFAULT_REQUEST_TIMEOUT_SECONDS
        ))
    except GenerationError as error:
        request.state.completion_outcome = FAILURE_OUTCOMES[error.failure]
        return GENERATION_ERRORS[error.failure].response()

    return CompletionResponse(
        handle, request_id, created, model.info.alias,
        stream=inputs.stream, include_usage=inputs.include_usage,
    )
