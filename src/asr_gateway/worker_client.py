"""HTTP client for the internal worker contract."""

from __future__ import annotations

import httpx
from pydantic import ValidationError

from asr_contracts import WorkerTranscribeRequest, WorkerTranscribeResponse
from asr_gateway.manifest import ModelEntry


class WorkerError(Exception):
    """The worker could not be reached or returned an invalid response."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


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
                raise WorkerError("model has no worker endpoint configured")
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
            raise WorkerError("worker request failed") from exc

        if response.status_code >= 400:
            raise WorkerError(
                f"worker returned HTTP {response.status_code}",
                status_code=response.status_code,
            )

        try:
            payload = response.json()
        except ValueError as exc:
            raise WorkerError("worker returned non-JSON response") from exc

        try:
            result = WorkerTranscribeResponse.model_validate(payload)
        except ValidationError as exc:
            raise WorkerError("worker returned an invalid response shape") from exc

        if result.request_id != request.request_id:
            raise WorkerError("worker response request_id did not match the request")
        if result.model_id != model.id:
            raise WorkerError("worker response model_id did not match the request")
        expected_ids = [chunk.id for chunk in request.chunks]
        actual_ids = [chunk.id for chunk in result.chunks]
        if actual_ids != expected_ids:
            raise WorkerError("worker response chunks did not match the request order")
        return result
