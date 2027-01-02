"""
Domain exceptions for FastAPI serving layer (following ServiceError pattern).
"""


class ServiceError(Exception):
    """Base domain exception carrying HTTP status code and machine-readable error code."""

    status_code: int = 500
    code: str = "INTERNAL_ERROR"


class PipelineNotReadyError(ServiceError):
    status_code = 503
    code = "PIPELINE_NOT_READY"


class InvalidInputError(ServiceError):
    status_code = 400
    code = "INVALID_INPUT"


class ResourceNotFoundError(ServiceError):
    status_code = 404
    code = "RESOURCE_NOT_FOUND"


class ResourceConflictError(ServiceError):
    status_code = 409
    code = "RESOURCE_CONFLICT"


class StorageOperationError(ServiceError):
    status_code = 500
    code = "STORAGE_ERROR"
