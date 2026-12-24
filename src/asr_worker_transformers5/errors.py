"""Normalized worker errors and retryability classification."""

from __future__ import annotations

from typing import Any


class WorkerError(Exception):
    """An error returned by the worker in the normalized error envelope."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        code: str = "worker_failure",
        retryable: bool = True,
        error_type: str = "worker_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.retryable = retryable
        self.error_type = error_type

    def envelope(self) -> dict[str, Any]:
        return {
            "error": {
                "message": self.message,
                "type": self.error_type,
                "code": self.code,
                "retryable": self.retryable,
            }
        }


class InvalidRequestError(WorkerError):
    def __init__(self, message: str, *, code: str = "invalid_request") -> None:
        super().__init__(message, status_code=422, code=code, retryable=False)


class InvalidAudioError(InvalidRequestError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="invalid_audio")


class InvalidLanguageError(InvalidRequestError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="invalid_language")


class UnsupportedLanguageError(InvalidRequestError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="unsupported_language")


class InvalidAdapterOptionsError(InvalidRequestError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="invalid_adapter_options")


class ModelMismatchError(InvalidRequestError):
    def __init__(self, message: str) -> None:
        super().__init__(message, code="model_mismatch")


class DeterministicInferenceError(WorkerError):
    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            status_code=422,
            code="inference_invalid",
            retryable=False,
        )


class RuntimeFailureError(WorkerError):
    def __init__(self, message: str, *, code: str = "inference_failed") -> None:
        super().__init__(message, status_code=503, code=code, retryable=True)


class SnapshotValidationError(WorkerError):
    """The mounted model snapshot is missing required or valid files."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            status_code=422,
            code="invalid_snapshot",
            retryable=False,
        )


class WorkerStartupError(WorkerError):
    """The runtime failed to load the model during startup."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            status_code=503,
            code="startup_failed",
            retryable=True,
        )


def classify_runtime_exception(exc: Exception) -> WorkerError:
    """Classify an exception from the inference runtime without exposing content."""

    if isinstance(exc, WorkerError):
        return exc
    if isinstance(exc, (ValueError, TypeError)):
        return DeterministicInferenceError(
            "The inference runtime rejected the input as invalid."
        )
    if isinstance(exc, MemoryError) or any(
        cls.__name__ == "OutOfMemoryError" for cls in type(exc).__mro__
    ):
        return RuntimeFailureError(
            "The inference runtime ran out of memory.", code="out_of_memory"
        )
    return RuntimeFailureError("The inference runtime failed.")


__all__ = [
    "DeterministicInferenceError",
    "InvalidAdapterOptionsError",
    "InvalidAudioError",
    "InvalidLanguageError",
    "InvalidRequestError",
    "ModelMismatchError",
    "RuntimeFailureError",
    "SnapshotValidationError",
    "UnsupportedLanguageError",
    "WorkerError",
    "WorkerStartupError",
    "classify_runtime_exception",
]
