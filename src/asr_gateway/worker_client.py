"""HTTP client for the internal worker contract."""

from __future__ import annotations

from typing import Any

import httpx
from pydantic import ValidationError

from asr_contracts import WorkerTranscribeRequest, WorkerTranscribeResponse
from asr_gateway.manifest import ModelEntry


class WorkerError(Exception):
    """The worker could not be reached or returned an invalid response."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        code: str | None = None,
        retryable: bool | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code
        self.retryable = retryable


class WorkerClient:
    def __init__(self, *, internal_token: str, request_timeout_seconds: float) -> None:
        self._internal_token = internal_token
        self._request_timeout_seconds = request_timeout_seconds

    async def transcribe(
        self,
        model: ModelEntry,
        request: WorkerTranscribeRequest,
        *,
        base_url: str | None = None,
    ) -> WorkerTranscribeResponse:
        address = base_url
        if address is None:
            if model.worker_url is None:
                raise WorkerError(
                    "model has no worker endpoint configured",
                    code="worker_unavailable",
                    retryable=True,
                )
            address = model.worker_base_url
        headers = {
            "Authorization": f"Bearer {self._internal_token}",
            "X-Request-ID": request.request_id,
        }
        timeout = httpx.Timeout(self._request_timeout_seconds, connect=5.0)
        try:
            async with httpx.AsyncClient(
                base_url=address,
                headers=headers,
                timeout=timeout,
                trust_env=False,
            ) as client:
                response = await client.post(
                    "/transcribe", json=request.model_dump(mode="json")
                )
        except httpx.HTTPError as exc:
            raise WorkerError(
                "worker request failed",
                code="worker_unavailable",
                retryable=True,
            ) from exc

        if response.status_code >= 400:
            message, code, retryable = _parse_error_response(
                response, status_code=response.status_code
            )
            raise WorkerError(
                message,
                status_code=response.status_code,
                code=code,
                retryable=retryable,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise WorkerError(
                "worker returned non-JSON response",
                code="worker_invalid_response",
                retryable=True,
            ) from exc

        try:
            result = WorkerTranscribeResponse.model_validate(payload)
        except ValidationError as exc:
            raise WorkerError(
                "worker returned an invalid response shape",
                code="worker_invalid_response",
                retryable=True,
            ) from exc

        if result.request_id != request.request_id:
            raise WorkerError(
                "worker response request_id did not match the request",
                code="worker_invalid_response",
                retryable=True,
            )
        if result.model_id != model.id:
            raise WorkerError(
                "worker response model_id did not match the request",
                code="worker_invalid_response",
                retryable=True,
            )
        expected_ids = [chunk.id for chunk in request.chunks]
        actual_ids = [chunk.id for chunk in result.chunks]
        if actual_ids != expected_ids:
            raise WorkerError(
                "worker response chunks did not match the request order",
                code="worker_invalid_response",
                retryable=True,
            )
        return result


def _parse_error_response(
    response: httpx.Response, *, status_code: int
) -> tuple[str, str, bool]:
    default_message = f"worker returned HTTP {status_code}"
    default_code = "worker_failure" if status_code >= 500 else "invalid_request"
    default_retryable = status_code >= 500
    try:
        payload: Any = response.json()
    except ValueError:
        return default_message, default_code, default_retryable
    if not isinstance(payload, dict):
        return default_message, default_code, default_retryable
    error = payload.get("error")
    if not isinstance(error, dict):
        return default_message, default_code, default_retryable
    raw_message = error.get("message")
    message = raw_message if isinstance(raw_message, str) and raw_message else default_message
    raw_code = error.get("code")
    code = raw_code if isinstance(raw_code, str) and raw_code else default_code
    raw_retryable = error.get("retryable")
    retryable = (
        raw_retryable if isinstance(raw_retryable, bool) else default_retryable
    )
    return message, code, retryable
