"""HTTP health and model discovery routes."""

from http import HTTPStatus

from fastapi import APIRouter, Request, Response

from .errors import MODEL_NOT_READY
from .state import ServingPhase

NOT_READY_STATUS = "not_ready"
router = APIRouter()


@router.get("/health/live")
async def liveness() -> dict:
    return {"status": "live"}

@router.get("/health/ready")
async def readiness(request: Request, response: Response) -> dict:
    if request.app.state.serving.snapshot.ready_model is None:
        response.status_code = HTTPStatus.SERVICE_UNAVAILABLE
        return {"status": NOT_READY_STATUS}
    return {"status": ServingPhase.READY.value}

@router.get("/v1/models")
async def models(request: Request, response: Response) -> dict:
    model = request.app.state.serving.snapshot.ready_model
    if model is None:
        response.status_code = MODEL_NOT_READY.status
        return MODEL_NOT_READY.body()
    return {
        "object": "list",
        "data": [
            {
                "id": model.info.alias,
                "object": "model",
                "created": model.created,
                "owned_by": "local",
            }
        ],
    }
