"""Normalized worker errors and retryability classification."""

from __future__ import annotations

from typing import Any

DETERMINISTIC_VLLM_STATUS_CODES = frozenset({400, 404, 409, 410, 415, 422})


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


class WorkerUnhealthyError(WorkerError):
    """The internal vLLM server is not ready or has crashed."""

    def __init__(self, message: str = "The internal vLLM server is unavailable.") -> None:
        super().__init__(
            message,
            status_code=503,
            code="unhealthy",
            retryable=True,
        )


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
    """The worker or its internal vLLM server failed to start."""

    def __init__(self, message: str) -> None:
        super().__init__(
            message,
            status_code=503,
            code="startup_failed",
            retryable=True,
        )


def _looks_like_out_of_memory(message: str) -> bool:
    lowered = message.lower().replace(" ", "")
    return "outofmemory" in lowered or "outofmemoryerror" in lowered


def classify_vllm_http_error(status_code: int, body: str = "") -> WorkerError:
    """Classify an HTTP error returned by the internal vLLM OpenAI server."""

    if _looks_like_out_of_memory(body):
        return RuntimeFailureError(
            "The internal vLLM runtime ran out of memory.",
            code="out_of_memory",
        )
    if status_code in DETERMINISTIC_VLLM_STATUS_CODES:
        return DeterministicInferenceError(
            "The internal vLLM server rejected the transcription request as invalid."
        )
    if 400 <= status_code < 500 and status_code not in (408, 429):
        # Authentication/authorization failures point at local worker
        # infrastructure or configuration rather than bad user audio.
        if status_code in (401, 403):
            return RuntimeFailureError(
                "The internal vLLM server rejected the worker's local credentials."
            )
        return DeterministicInferenceError(
            "The internal vLLM server rejected the transcription request as invalid."
        )
    return RuntimeFailureError(
        "The internal vLLM server failed to transcribe the audio."
    )


def classify_runtime_exception(exc: Exception) -> WorkerError:
    """Classify an exception from the transcription runtime without leaking text."""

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
            "The inference runtime ran out of memory.",
            code="out_of_memory",
        )
    if _looks_like_out_of_memory(str(exc)):
        return RuntimeFailureError(
            "The inference runtime ran out of memory.",
            code="out_of_memory",
        )
    return RuntimeFailureError("The inference runtime failed.")


__all__ = [
    "DETERMINISTIC_VLLM_STATUS_CODES",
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
    "WorkerUnhealthyError",
    "classify_runtime_exception",
    "classify_vllm_http_error",
]
