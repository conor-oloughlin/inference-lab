"""Public HTTP errors with fixed messages that omit request and backend details."""

from dataclasses import dataclass
from http import HTTPStatus

from fastapi.responses import JSONResponse

from inference_lab.contracts import Failure


@dataclass(frozen=True, slots=True)
class ErrorEnvelope:
    status: HTTPStatus
    code: str
    type: str
    message: str

    def body(self, param: str | None = None) -> dict:
        return {
            "error": {
                "message": self.message,
                "type": self.type,
                "code": self.code,
                "param": param,
            }
        }

    def response(self, param: str | None = None) -> JSONResponse:
        return JSONResponse(self.body(param), status_code=self.status)


TOO_LARGE = ErrorEnvelope(
    HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "request_too_large", "invalid_request_error",
    "The request body exceeds the configured byte limit.",
)
INVALID_REQUEST = ErrorEnvelope(
    HTTPStatus.BAD_REQUEST, "invalid_request", "invalid_request_error",
    "The request contains invalid or unsupported fields.",
)
MODEL_NOT_FOUND = ErrorEnvelope(
    HTTPStatus.NOT_FOUND, "model_not_found", "invalid_request_error",
    "The requested model does not match the loaded model.",
)
MODEL_NOT_READY = ErrorEnvelope(
    HTTPStatus.SERVICE_UNAVAILABLE, Failure.NOT_READY.value, "server_error",
    "The model or inference worker is not ready.",
)
GENERATION_ERRORS = {
    Failure.NOT_READY: MODEL_NOT_READY,
    Failure.CANCELLED: MODEL_NOT_READY,
    Failure.OVERLOADED: ErrorEnvelope(
        HTTPStatus.TOO_MANY_REQUESTS, Failure.OVERLOADED.value, "rate_limit_error",
        "The inference queue is full. Try again later.",
    ),
    Failure.TOKEN_LIMIT: ErrorEnvelope(
        HTTPStatus.BAD_REQUEST, Failure.TOKEN_LIMIT.value, "invalid_request_error",
        "The request exceeds the configured token limits or the model context window.",
    ),
    Failure.TIMEOUT: ErrorEnvelope(
        HTTPStatus.GATEWAY_TIMEOUT, Failure.TIMEOUT.value, "server_error",
        "The request deadline expired before completion.",
    ),
    Failure.BACKEND: ErrorEnvelope(
        HTTPStatus.INTERNAL_SERVER_ERROR, Failure.BACKEND.value, "server_error",
        "Inference failed.",
    ),
}
