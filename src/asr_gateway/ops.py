"""Separate ops listener exposing liveness, readiness, and metrics."""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import RequestResponseEndpoint

from asr_contracts.http import resolve_request_id
from asr_contracts.supervisor import WORKER_STATES
from asr_gateway.catalog import CatalogService
from asr_gateway.config import Settings
from asr_gateway.control_store import CONTROL_DATABASE_NAME, ControlStore
from asr_gateway.job_store import JOBS_DATABASE_NAME, JobStore
from asr_gateway.manifest import ModelRegistry
from asr_gateway.metrics import Metrics
from asr_gateway.observability import RecentErrorStore
from asr_gateway.request_context import request_log_extra
from asr_gateway.scheduler import SchedulerRegistry
from asr_gateway.worker_router import WorkerRouter

logger = logging.getLogger("asr_gateway.ops")


def create_ops_app(
    settings: Settings,
    worker_router: WorkerRouter,
    *,
    metrics: Metrics | None = None,
    schedulers: SchedulerRegistry | None = None,
    job_store: JobStore | None = None,
    recent_errors: RecentErrorStore | None = None,
    control_store: ControlStore | None = None,
    catalog_service: CatalogService | None = None,
) -> FastAPI:
    gateway_state = getattr(worker_router, "gateway_state", None)
    if metrics is None and gateway_state is not None:
        metrics = getattr(gateway_state, "metrics", None)
    if schedulers is None and gateway_state is not None:
        schedulers = getattr(gateway_state, "schedulers", None)
    if job_store is None and gateway_state is not None:
        job_store = getattr(gateway_state, "job_store", None)
    if recent_errors is None and gateway_state is not None:
        recent_errors = getattr(gateway_state, "recent_errors", None)
    if control_store is None and gateway_state is not None:
        control_store = getattr(gateway_state, "control_store", None)
    if catalog_service is None and gateway_state is not None:
        catalog_service = getattr(gateway_state, "catalog_service", None)
    if control_store is None:
        control_store = ControlStore(
            settings.state_directory / CONTROL_DATABASE_NAME
        )
    if metrics is None:
        metrics = Metrics()

    app = FastAPI(
        title="ASR Gateway Ops",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    app.state.worker_router = worker_router
    app.state.metrics = metrics
    app.state.schedulers = schedulers
    app.state.job_store = job_store
    app.state.recent_errors = recent_errors
    app.state.control_store = control_store
    app.state.catalog_service = catalog_service

    @app.middleware("http")
    async def ops_request_context(
        request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        request_id = resolve_request_id(request.headers.get("x-request-id"))
        request.state.request_id = request_id
        started = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "ops.request.failed",
                extra={
                    **request_log_extra(request, "ops.request.failed"),
                    "status_code": 500,
                    "duration_ms": round((time.perf_counter() - started) * 1000, 3),
                },
            )
            raise
        response.headers["X-Request-ID"] = request_id
        extra = request_log_extra(request, "ops.request.completed")
        extra.update(
            {
                "status_code": response.status_code,
                "duration_ms": round((time.perf_counter() - started) * 1000, 3),
            }
        )
        logger.info("ops.request.completed", extra=extra)
        return response

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        state_ok = _state_directory_ready(settings.state_directory)
        database_ok = _database_ready(settings, job_store)
        control_database_ok = _control_database_ready(control_store)
        catalog_sync_ok = True
        catalog_sync_detail = "ok"
        if catalog_service is not None:
            sync_state = catalog_service.sync_state
            if not sync_state.synchronized:
                catalog_sync_ok = False
                catalog_sync_detail = (
                    "unsynchronized"
                    if sync_state.last_error is None
                    else "unsynchronized: " + sync_state.last_error
                )
        try:
            control_plane = await worker_router.control_plane_readiness()
            control_plane_detail = control_plane.detail
            control_plane_ready = control_plane.ready
        except Exception as exc:  # pragma: no cover - defensive boundary
            control_plane_detail = f"supervisor unavailable: {exc.__class__.__name__}"
            control_plane_ready = False
        checks = {
            "state": "ok" if state_ok else "unavailable",
            "database": "ok" if database_ok else "unavailable",
            "control_database": "ok" if control_database_ok else "unavailable",
            "catalog_sync": catalog_sync_detail,
            "control_plane": control_plane_detail,
        }
        if (
            state_ok
            and database_ok
            and control_database_ok
            and catalog_sync_ok
            and control_plane_ready
        ):
            return JSONResponse(
                status_code=200,
                content={"status": "ok", "checks": checks},
            )
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "checks": checks},
        )

    @app.get("/metrics")
    async def metrics_endpoint() -> Response:
        queues = schedulers.snapshot() if schedulers is not None else None
        jobs = _job_counts(settings, job_store)
        worker_states = await _worker_states(settings, worker_router)
        content = app.state.metrics.render(
            queues=queues,
            jobs=jobs,
            worker_states=worker_states,
        )
        return Response(
            content=content,
            media_type="text/plain; version=0.0.4; charset=utf-8",
        )

    return app


def _state_directory_ready(directory: Path) -> bool:
    return directory.is_dir() and os.access(directory, os.R_OK | os.W_OK | os.X_OK)


@contextmanager
def _job_store_for(
    settings: Settings, job_store: JobStore | None
) -> Iterator[JobStore]:
    if job_store is not None:
        yield job_store
        return
    store = JobStore(settings.state_directory / JOBS_DATABASE_NAME)
    try:
        yield store
    finally:
        store.close()


def _database_ready(settings: Settings, job_store: JobStore | None) -> bool:
    try:
        with _job_store_for(settings, job_store) as store:
            return bool(store.health())
    except Exception:
        return False


def _control_database_ready(control_store: ControlStore) -> bool:
    try:
        return bool(control_store.health())
    except Exception:
        return False


def _job_counts(
    settings: Settings, job_store: JobStore | None
) -> dict[str, int] | None:
    try:
        with _job_store_for(settings, job_store) as store:
            return store.count_by_status()
    except Exception:
        return None


def _enabled_model_ids(
    settings: Settings, worker_router: WorkerRouter
) -> list[str]:
    gateway_state = getattr(worker_router, "gateway_state", None)
    registry = getattr(gateway_state, "registry", None)
    if isinstance(registry, ModelRegistry):
        return [model.id for model in registry.enabled_models]
    return [model.id for model in settings.manifest.models if model.enabled]


async def _worker_states(
    settings: Settings, worker_router: WorkerRouter
) -> dict[str, str]:
    enabled_ids = _enabled_model_ids(settings, worker_router)
    states = {model_id: "stopped" for model_id in enabled_ids}
    if not enabled_ids:
        return states
    try:
        workers = await worker_router.list_workers()
    except Exception:
        return {model_id: "unhealthy" for model_id in enabled_ids}
    for status in workers:
        if status.model_id in states and status.state in WORKER_STATES:
            states[status.model_id] = status.state
    return states


__all__ = ["create_ops_app"]
