"""Runtime startup errors."""


class ModelLoadError(RuntimeError):
    """The configured model could not be initialized with the requested settings."""


class BatchModelError(ModelLoadError):
    """The checkpoint requires an attention implementation outside the batch adapter."""
