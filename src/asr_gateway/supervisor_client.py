"""HTTP client for the supervisor's private internal API."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, NoReturn
from urllib.parse import quote

import httpx
from pydantic import ValidationError

from asr_contracts.supervisor import (
    CatalogSyncResponse,
    EnsureWorkerResponse,
    SupervisorReadiness,
    SupervisorWorkerList,
    SupervisorWorkerStatus,
)


class SupervisorUnavailable(Exception):
    """The supervisor could not be reached or returned an invalid response."""


class SupervisorCatalogRejected(Exception):
    """The supervisor rejected the pushed catalog."""

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class WorkerStartupFailed(Exception):
    """The supervisor could not start a worker for the requested model."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "worker_startup_failed",
        retry_after: int = 5,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.retry_after = retry_after


@dataclass(frozen=True)
class WorkerRoute:
    model_id: str
    address: str
    worker_id: str
    container_id: str | None
    lease_id: str | None
    started: bool = False


@dataclass(frozen=True)
class ControlPlaneHealth:
    ready: bool
    detail: str


class SupervisorClient:
    def __init__(
        self,
        base_url: str,
        *,
        internal_token: str,
        request_timeout_seconds: float = 310.0,
        health_timeout_seconds: float = 2.0,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._internal_token = internal_token
        self._request_timeout_seconds = request_timeout_seconds
        self._health_timeout_seconds = health_timeout_seconds

    def _headers(self, request_id: str | None) -> dict[str, str]:
        headers = {"Authorization": f"Bearer {self._internal_token}"}
        if request_id:
            headers["X-Request-ID"] = request_id
        return headers

    async def _request(
        self,
        method: str,
        path: str,
        *,
        request_id: str | None,
        timeout: float,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        try:
            async with httpx.AsyncClient(
                base_url=self._base_url,
                headers=self._headers(request_id),
                timeout=httpx.Timeout(timeout, connect=min(timeout, 5.0)),
                trust_env=False,
            ) as client:
                return await client.request(method, path, json=json_body)
        except httpx.HTTPError as exc:
            raise SupervisorUnavailable(
                f"supervisor request failed: {exc.__class__.__name__}"
            ) from exc

    async def ensure_worker(self, model_id: str, request_id: str) -> WorkerRoute:
        path = f"/v1/workers/{quote(model_id, safe='')}/ensure"
        response = await self._request(
            "POST",
            path,
            request_id=request_id,
            timeout=self._request_timeout_seconds,
            json_body={"request_id": request_id},
        )
        if response.status_code == 200:
            try:
                payload = EnsureWorkerResponse.model_validate(response.json())
            except (ValueError, ValidationError) as exc:
                raise SupervisorUnavailable(
                    "supervisor returned an invalid ensure response"
                ) from exc
            if payload.model_id != model_id:
                raise SupervisorUnavailable(
                    "supervisor ensure response model_id did not match the request"
                )
            return WorkerRoute(
                model_id=payload.model_id,
                address=payload.address,
                worker_id=payload.worker_id,
                container_id=payload.container_id,
                lease_id=payload.lease_id,
                started=payload.started,
            )
        _raise_worker_error(
            response,
            model_id=model_id,
            server_message="supervisor failed to ensure the worker",
            action="ensure request",
        )

    async def release_worker(
        self, model_id: str, lease_id: str, request_id: str | None = None
    ) -> None:
        path = f"/v1/workers/{quote(model_id, safe='')}/release"
        response = await self._request(
            "POST",
            path,
            request_id=request_id,
            timeout=min(self._request_timeout_seconds, 10.0),
            json_body={"lease_id": lease_id},
        )
        if response.status_code != 200:
            raise SupervisorUnavailable(
                f"supervisor release failed with HTTP {response.status_code}"
            )

    async def sync_catalog(
        self,
        generation: int,
        manifest: dict[str, Any],
        *,
        reason: str | None = None,
        request_id: str | None = None,
    ) -> CatalogSyncResponse:
        response = await self._request(
            "POST",
            "/v1/catalog",
            request_id=request_id,
            timeout=min(self._request_timeout_seconds, 60.0),
            json_body={
                "generation": generation,
                "manifest": manifest,
                "reason": reason,
            },
        )
        if response.status_code == 200:
            try:
                payload = CatalogSyncResponse.model_validate(response.json())
            except (ValueError, ValidationError) as exc:
                raise SupervisorUnavailable(
                    "supervisor returned an invalid catalog sync response"
                ) from exc
            if payload.generation != generation:
                raise SupervisorUnavailable(
                    "supervisor catalog sync response generation did not match"
                )
            return payload
        if response.status_code == 422:
            raise SupervisorCatalogRejected(
                _error_message(response) or "supervisor rejected the model catalog"
            )
        if response.status_code in (401, 403):
            raise SupervisorUnavailable("supervisor rejected the gateway internal token")
        if response.status_code >= 500:
            raise SupervisorUnavailable(
                _error_message(response)
                or f"supervisor catalog sync failed with HTTP {response.status_code}"
            )
        raise SupervisorUnavailable(
            _error_message(response)
            or f"supervisor catalog sync failed with HTTP {response.status_code}"
        )

    async def list_workers(self, request_id: str | None = None) -> list[SupervisorWorkerStatus]:
        response = await self._request(
            "GET",
            "/v1/workers",
            request_id=request_id,
            timeout=min(self._request_timeout_seconds, 10.0),
        )
        if response.status_code == 200:
            try:
                payload = SupervisorWorkerList.model_validate(response.json())
            except (ValueError, ValidationError) as exc:
                raise SupervisorUnavailable(
                    "supervisor returned an invalid worker list response"
                ) from exc
            return list(payload.workers)
        if response.status_code in (401, 403):
            raise SupervisorUnavailable("supervisor rejected the gateway internal token")
        raise SupervisorUnavailable(
            _error_message(response)
            or f"supervisor worker listing failed with HTTP {response.status_code}"
        )

    async def preload_worker(
        self, model_id: str, request_id: str | None = None
    ) -> SupervisorWorkerStatus:
        path = f"/v1/workers/{quote(model_id, safe='')}/preload"
        return await self._worker_action(
            "POST",
            path,
            model_id=model_id,
            request_id=request_id,
            timeout=self._request_timeout_seconds,
        )

    async def unload_worker(
        self, model_id: str, request_id: str | None = None
    ) -> SupervisorWorkerStatus:
        path = f"/v1/workers/{quote(model_id, safe='')}/unload"
        return await self._worker_action(
            "POST",
            path,
            model_id=model_id,
            request_id=request_id,
            timeout=self._request_timeout_seconds,
        )

    async def _worker_action(
        self,
        method: str,
        path: str,
        *,
        model_id: str,
        request_id: str | None,
        timeout: float,
    ) -> SupervisorWorkerStatus:
        response = await self._request(
            method,
            path,
            request_id=request_id,
            timeout=timeout,
        )
        if response.status_code == 200:
            try:
                status = SupervisorWorkerStatus.model_validate(response.json())
            except (ValueError, ValidationError) as exc:
                raise SupervisorUnavailable(
                    "supervisor returned an invalid worker status response"
                ) from exc
            if status.model_id != model_id:
                raise SupervisorUnavailable(
                    "supervisor worker response model_id did not match the request"
                )
            return status
        _raise_worker_error(
            response,
            model_id=model_id,
            server_message="supervisor worker action failed",
            action="worker action",
        )

    async def readiness(self) -> ControlPlaneHealth:
        try:
            response = await self._request(
                "GET",
                "/readyz",
                request_id=None,
                timeout=self._health_timeout_seconds,
            )
        except SupervisorUnavailable as exc:
            return ControlPlaneHealth(ready=False, detail=str(exc))
        if response.status_code == 200:
            return ControlPlaneHealth(ready=True, detail="ok")
        try:
            payload = SupervisorReadiness.model_validate(response.json())
        except (ValueError, ValidationError):
            return ControlPlaneHealth(
                ready=False, detail=f"supervisor returned HTTP {response.status_code}"
            )
        if payload.unhealthy_models:
            return ControlPlaneHealth(
                ready=False,
                detail="unhealthy models: " + ", ".join(payload.unhealthy_models),
            )
        return ControlPlaneHealth(ready=False, detail="supervisor is degraded")


def _raise_worker_error(
    response: httpx.Response,
    *,
    model_id: str,
    server_message: str,
    action: str,
) -> NoReturn:
    message = _error_message(response)
    code = _error_code(response) or "worker_startup_failed"
    if response.status_code == 503:
        raise WorkerStartupFailed(
            message or f"supervisor could not start a worker for model {model_id!r}",
            code=code,
            retry_after=_retry_after(response),
        )
    if response.status_code == 404:
        raise WorkerStartupFailed(
            message or f"model {model_id!r} is not configured in the supervisor",
            code="model_not_found",
            retry_after=5,
        )
    if response.status_code in (401, 403):
        raise SupervisorUnavailable("supervisor rejected the gateway internal token")
    if response.status_code >= 500:
        raise WorkerStartupFailed(
            message or server_message,
            code=code,
            retry_after=_retry_after(response),
        )
    raise SupervisorUnavailable(
        message or f"supervisor rejected {action} with HTTP {response.status_code}"
    )


def _error_field(response: httpx.Response, field: str) -> str | None:
    try:
        payload = response.json()
    except ValueError:
        return None
    if not isinstance(payload, dict):
        return None
    error = payload.get("error")
    if isinstance(error, dict):
        value = error.get(field)
        if isinstance(value, str) and value:
            return value
    return None


def _error_message(response: httpx.Response) -> str | None:
    return _error_field(response, "message")


def _error_code(response: httpx.Response) -> str | None:
    return _error_field(response, "code")


def _retry_after(response: httpx.Response) -> int:
    raw = response.headers.get("retry-after")
    if raw is not None:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return 5


__all__ = [
    "ControlPlaneHealth",
    "SupervisorCatalogRejected",
    "SupervisorClient",
    "SupervisorUnavailable",
    "WorkerRoute",
    "WorkerStartupFailed",
]
