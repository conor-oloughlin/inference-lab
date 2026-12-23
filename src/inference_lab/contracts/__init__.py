"""Transport-independent interfaces for the MVP serving pipeline."""

from .backend import Backend
from .generation import Failure, GenerationError, GenerationEvent, GenerationFinished, TextDelta, Usage
from .metrics import MetricsRecorder, RequestOutcome
from .models import ModelInfo, PreparedPrompt
from .scheduling import GenerationRequest, ScheduledGeneration, Scheduler

__all__ = [
    "Backend", "Failure", "GenerationError", "GenerationEvent", "GenerationFinished",
    "GenerationRequest", "MetricsRecorder", "ModelInfo", "PreparedPrompt", "RequestOutcome",
    "ScheduledGeneration", "Scheduler", "TextDelta", "Usage",
]
