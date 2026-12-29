"""FastAPI application exposing the supervisor's private internal API."""

from __future__ import annotations

import hmac
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from asr_contracts.http import parse_bearer_token, resolve_request_id
from asr_contracts.supervisor import (
    CatalogSyncRequest,
    CatalogSyncResponse,
    EnsureWorkerRequest,
    EnsureWorkerResponse,
    ReleaseWorkerRequest,
    ReleaseWorkerResponse,
    StopWorkerResponse,
    SupervisorErrorDetail,
    SupervisorErrorEnvelope,
    SupervisorHealth,
    SupervisorReadiness,
    SupervisorWorkerList,
    SupervisorWorkerStatus,
)
from asr_gateway.manifest import Manifest, ManifestError, validate_manifest
from asr_logging import register_secret
from asr_supervisor.config import ConfigError, SupervisorConfig
from asr_supervisor.docker import DockerClient, HttpDockerClient
from asr_supervisor.health import (
    DockerWorkerAddressResolver,
    HttpWorkerHealthProbe,
    WorkerAddressResolver,
    WorkerHealthProbe,
)
from asr_supervisor.manager import (
    WorkerManager,
    WorkerNotFoundError,
    WorkerStartupError,
)

SERVICE_NAME = "asr-supervisor"
SERVICE_VERSION = "0.1.0"
COMPONENT = "supervisor"

logger = logging.getLogger("asr_supervisor.http")


class SupervisorHttpError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        code: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.code = code
        self.headers = headers or {}


def _error_response(
    status_code: int,
    message: str,
    *,
    code: str | None,
    headers: dict[str, str] | None = None,
) -> JSONResponse:
    envelope = SupervisorErrorEnvelope(error=SupervisorErrorDetail(message=message, code=code))
    return JSONResponse(
        status_code=status_code,
        content=envelope.model_dump(),
        headers=headers,
    )


def create_supervisor_app(
    config: SupervisorConfig,
    *,
    docker: DockerClient | None = None,
    health: WorkerHealthProbe | None = None,
    address_resolver: WorkerAddressResolver | None = None,
    manager: WorkerManager | None = None,
) -> FastAPI:
    register_secret(config.internal_token)
    if manager is None:
        docker_client = docker or HttpDockerClient(config.settings.docker.socket_path)
        manager = WorkerManager(
            config,
            docker=docker_client,
            health=health or HttpWorkerHealthProbe(),
            address_resolver=address_resolver
            or DockerWorkerAddressResolver(config.settings.docker.worker_port),
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await manager.start()
        try:
            yield
        finally:
            await manager.stop()

    app = FastAPI(
        title="ASR supervisor",
        version=SERVICE_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.config = config
    app.state.manager = manager

    def require_internal_token(request: Request) -> None:
        token = parse_bearer_token(request.headers.get("authorization"))
        if token is None or not hmac.compare_digest(
            token.encode("utf-8"), config.internal_token.encode("utf-8")
        ):
            raise SupervisorHttpError(
                401,
                "invalid or missing internal token",
                code="unauthorized",
                headers={"WWW-Authenticate": "Bearer"},
            )

    @app.exception_handler(SupervisorHttpError)
    async def supervisor_error_handler(request: Request, exc: SupervisorHttpError) -> JSONResponse:
        request.state.error_code = exc.code
        return _error_response(exc.status_code, exc.message, code=exc.code, headers=exc.headers)

    @app.exception_handler(WorkerNotFoundError)
    async def not_found_handler(request: Request, exc: WorkerNotFoundError) -> JSONResponse:
        request.state.error_code = "model_not_found"
        return _error_response(404, str(exc), code="model_not_found")

    @app.exception_handler(WorkerStartupError)
    async def startup_failed_handler(request: Request, exc: WorkerStartupError) -> JSONResponse:
        request.state.error_code = exc.code
        return _error_response(
            503,
            exc.message,
            code=exc.code,
            headers={"Retry-After": "5"},
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        request.state.error_code = "invalid_request"
        return _error_response(422, "invalid request shape", code="invalid_request")

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = "not_found" if exc.status_code == 404 else "http_error"
        request.state.error_code = code
        detail = exc.detail if isinstance(exc.detail, str) else "request failed"
        return _error_response(exc.status_code, detail, code=code)

    @app.exception_handler(Exception)
    async def unexpected_error_handler(request: Request, _exc: Exception) -> JSONResponse:
        request.state.error_code = "supervisor_error"
        return _error_response(500, "internal supervisor error", code="supervisor_error")

    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next: Any) -> Any:
        request_id = resolve_request_id(request.headers.get("x-request-id"))
        request.state.request_id = request_id
        path_parts = request.url.path.strip("/").split("/")
        if len(path_parts) >= 3 and path_parts[:2] == ["v1", "workers"]:
            request.state.model_id = path_parts[2]
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            request.state.error_code = "supervisor_error"
            logger.exception(
                "supervisor request failed",
                extra=_log_extra(request, "request.failed", 500, started),
            )
            response = _error_response(500, "internal supervisor error", code="supervisor_error")
        payload = _log_extra(request, "request.completed", response.status_code, started)
        response.headers["X-Request-ID"] = request_id
        log_level = logging.INFO if response.status_code < 400 else logging.WARNING
        logger.log(log_level, "supervisor request completed", extra=payload)
        return response

    def _log_extra(
        request: Request, event: str, status_code: int, started: float
    ) -> dict[str, object]:
        return {
            "event": event,
            "component": COMPONENT,
            "request_id": getattr(request.state, "request_id", None),
            "model_id": getattr(request.state, "model_id", None),
            "worker_id": getattr(request.state, "worker_id", None),
            "method": request.method,
            "path": request.url.path,
            "status_code": status_code,
            "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            "error_code": getattr(request.state, "error_code", None),
        }

    @app.get("/healthz", response_model=SupervisorHealth)
    async def healthz() -> SupervisorHealth:
        return SupervisorHealth(status="ok", service=SERVICE_NAME, version=SERVICE_VERSION)

    @app.get("/readyz", response_model=SupervisorReadiness)
    async def readyz() -> JSONResponse:
        readiness = manager.readiness()
        status_code = 200 if readiness.status == "ok" else 503
        return JSONResponse(
            status_code=status_code,
            content=readiness.model_dump(mode="json"),
        )

    @app.post(
        "/v1/catalog",
        response_model=CatalogSyncResponse,
        dependencies=[Depends(require_internal_token)],
    )
    async def sync_catalog(body: CatalogSyncRequest) -> CatalogSyncResponse:
        try:
            manifest = Manifest.model_validate(body.manifest)
            validate_manifest(manifest)
            _validate_catalog_images(config, manifest)
        except (ManifestError, ConfigError) as exc:
            raise SupervisorHttpError(
                422,
                str(exc),
                code="invalid_catalog",
            ) from None
        enabled_ids = await manager.apply_catalog(manifest)
        return CatalogSyncResponse(
            generation=body.generation,
            accepted=True,
            enabled_models=enabled_ids,
        )

    @app.get(
        "/v1/workers",
        response_model=SupervisorWorkerList,
        dependencies=[Depends(require_internal_token)],
    )
    async def list_workers() -> SupervisorWorkerList:
        return SupervisorWorkerList(workers=manager.statuses())

    @app.get(
        "/v1/workers/{model_id}",
        response_model=SupervisorWorkerStatus,
        dependencies=[Depends(require_internal_token)],
    )
    async def get_worker(model_id: str, request: Request) -> SupervisorWorkerStatus:
        status = manager.status(model_id)
        request.state.worker_id = status.worker_id
        return status

    @app.post(
        "/v1/workers/{model_id}/ensure",
        response_model=EnsureWorkerResponse,
        dependencies=[Depends(require_internal_token)],
    )
    async def ensure_worker(
        model_id: str,
        request: Request,
        body: EnsureWorkerRequest | None = None,
    ) -> EnsureWorkerResponse:
        request_id = getattr(request.state, "request_id", None)
        if body is not None and body.request_id:
            request_id = body.request_id
            request.state.request_id = request_id
        response = await manager.ensure_worker(model_id, request_id=request_id)
        request.state.worker_id = response.worker_id
        return response

    @app.post(
        "/v1/workers/{model_id}/release",
        response_model=ReleaseWorkerResponse,
        dependencies=[Depends(require_internal_token)],
    )
    async def release_worker(
        model_id: str,
        body: ReleaseWorkerRequest,
        request: Request,
    ) -> ReleaseWorkerResponse:
        active = await manager.release_worker(model_id, body.lease_id)
        status = manager.status(model_id)
        request.state.worker_id = status.worker_id
        return ReleaseWorkerResponse(model_id=status.model_id, active_leases=active)

    @app.post(
        "/v1/workers/{model_id}/stop",
        response_model=StopWorkerResponse,
        dependencies=[Depends(require_internal_token)],
    )
    async def stop_worker(model_id: str, request: Request) -> StopWorkerResponse:
        status = await manager.stop_worker(
            model_id, request_id=getattr(request.state, "request_id", None)
        )
        request.state.worker_id = status.worker_id
        return StopWorkerResponse(
            model_id=status.model_id,
            state=status.state,
            stopped=status.state == "stopped",
        )

    @app.post(
        "/v1/workers/{model_id}/preload",
        response_model=SupervisorWorkerStatus,
        dependencies=[Depends(require_internal_token)],
    )
    async def preload_worker(model_id: str, request: Request) -> SupervisorWorkerStatus:
        status = await manager.preload_worker(
            model_id, request_id=getattr(request.state, "request_id", None)
        )
        request.state.worker_id = status.worker_id
        return status

    @app.post(
        "/v1/workers/{model_id}/unload",
        response_model=SupervisorWorkerStatus,
        dependencies=[Depends(require_internal_token)],
    )
    async def unload_worker(model_id: str, request: Request) -> SupervisorWorkerStatus:
        status = await manager.unload_worker(
            model_id, request_id=getattr(request.state, "request_id", None)
        )
        request.state.worker_id = status.worker_id
        return status

    return app


def _validate_catalog_images(config: SupervisorConfig, manifest: Manifest) -> None:
    for entry in manifest.models:
        if entry.enabled and config.settings.image_for_adapter(entry.adapter) is None:
            raise ConfigError(
                f"enabled model {entry.id!r} uses adapter {entry.adapter!r}, "
                "which has no image in the supervisor [docker.images] allowlist"
            )


__all__ = ["SupervisorHttpError", "create_supervisor_app"]
