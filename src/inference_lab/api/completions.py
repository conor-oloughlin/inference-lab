"""Non-streaming legacy text completions."""

from asyncio import CancelledError
from dataclasses import dataclass
from time import monotonic, time
from uuid import uuid4

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from inference_lab.contracts import (
    Failure, GenerationError, GenerationFinished, GenerationRequest, ScheduledGeneration, TextDelta,
)

from .errors import GENERATION_ERRORS, INVALID_REQUEST, MODEL_NOT_FOUND, MODEL_NOT_READY

DEFAULT_REQUEST_TIMEOUT_SECONDS = 120
_ALLOWED_FIELDS = {"model", "prompt", "max_tokens", "stream"}
router = APIRouter()


class InvalidCompletion(ValueError):
    def __init__(self, param: str | None = None) -> None:
        super().__init__()
        self.param = param


@dataclass(frozen=True, slots=True)
class CompletionInput:
    model: str
    prompt: str
    max_tokens: int


async def _parse_input(request: Request) -> CompletionInput:
    try:
        body = await request.json()
    except (ValueError, RecursionError) as error:
        raise InvalidCompletion() from error

    if not isinstance(body, dict):
        raise InvalidCompletion()
    if "stream_options" in body:
        raise InvalidCompletion("stream_options")
    if body.keys() - _ALLOWED_FIELDS:
        raise InvalidCompletion()
    if body.get("stream", False) is not False:
        raise InvalidCompletion("stream")

    model = body.get("model")
    prompt = body.get("prompt")
    max_tokens = body.get("max_tokens")
    if not isinstance(model, str) or not model:
        raise InvalidCompletion("model")
    if not isinstance(prompt, str) or not prompt:
        raise InvalidCompletion("prompt")
    if type(max_tokens) is not int or max_tokens < 1:
        raise InvalidCompletion("max_tokens")
    return CompletionInput(model, prompt, max_tokens)


async def _collect(handle: ScheduledGeneration) -> tuple[str, GenerationFinished]:
    pieces: list[str] = []
    finish: GenerationFinished | None = None
    try:
        async for event in handle:
            if isinstance(event, TextDelta):
                pieces.append(event.text)
            else:
                finish = event
    except CancelledError:
        handle.cancel()
        raise

    if finish is None:
        raise GenerationError(Failure.BACKEND)
    return "".join(pieces), finish


@router.post("/v1/completions")
async def completions(request: Request) -> JSONResponse:
    try:
        inputs = await _parse_input(request)
    except InvalidCompletion as error:
        return INVALID_REQUEST.response(error.param)

    snapshot = request.app.state.serving.snapshot
    model, scheduler = snapshot.ready_model, snapshot.scheduler
    if model is None or scheduler is None:
        return MODEL_NOT_READY.response()
    if inputs.model != model.info.alias:
        return MODEL_NOT_FOUND.response("model")

    request_id = f"cmpl_{uuid4().hex}"
    created = int(time())
    try:
        handle = scheduler.submit(GenerationRequest(
            request_id, inputs.prompt, inputs.max_tokens, monotonic() + DEFAULT_REQUEST_TIMEOUT_SECONDS
        ))
        text, finish = await _collect(handle)
    except GenerationError as error:
        return GENERATION_ERRORS[error.failure].response()

    return JSONResponse({
        "id": request_id,
        "object": "text_completion",
        "created": created,
        "model": model.info.alias,
        "choices": [{"text": text, "index": 0, "logprobs": None, "finish_reason": finish.reason}],
        "usage": {
            "prompt_tokens": finish.usage.prompt_tokens,
            "completion_tokens": finish.usage.completion_tokens,
            "total_tokens": finish.usage.total_tokens,
        },
    })
