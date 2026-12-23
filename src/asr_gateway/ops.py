"""Separate ops listener exposing liveness, readiness, and metrics."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse, Response

from asr_gateway.config import Settings
from asr_gateway.job_store import JobStore
from asr_gateway.metrics import Metrics
from asr_gateway.observability import RecentErrorStore
from asr_gateway.scheduler import SchedulerRegistry
from asr_gateway.worker_router import WorkerRouter

WORKER_STATES = ("stopped", "starting", "running", "unhealthy", "stopping")


def create_ops_app(
    settings: Settings,
    worker_router: WorkerRouter,
    *,
    metrics: Metrics | None = None,
    schedulers: SchedulerRegistry | None = None,
    job_store: JobStore | None = None,
    recent_errors: RecentErrorStore | None = None,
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

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        state_ok = _state_directory_ready(settings.state_directory)
        database_ok = _database_ready(settings, job_store)
        manifest_ok = _manifest_ready(settings)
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
            "manifest": "ok" if manifest_ok else "unavailable",
            "control_plane": control_plane_detail,
        }
        if state_ok and database_ok and manifest_ok and control_plane_ready:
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


def _database_ready(settings: Settings, job_store: JobStore | None) -> bool:
    if job_store is not None:
        try:
            return bool(job_store.health())
        except Exception:
            return False
    store = JobStore(settings.state_directory / "jobs.sqlite3")
    try:
        return bool(store.health())
    except Exception:
        return False
    finally:
        store.close()


def _manifest_ready(settings: Settings) -> bool:
    try:
        manifest = settings.manifest
        if manifest is None:
            return False
        return settings.gateway.manifest.path.is_file()
    except OSError:
        return False


def _job_counts(
    settings: Settings, job_store: JobStore | None
) -> dict[str, int] | None:
    if job_store is not None:
        try:
            return job_store.count_by_status()
        except Exception:
            return None
    store = JobStore(settings.state_directory / "jobs.sqlite3")
    try:
        return store.count_by_status()
    except Exception:
        return None
    finally:
        store.close()


async def _worker_states(
    settings: Settings, worker_router: WorkerRouter
) -> dict[str, str]:
    enabled_ids = [model.id for model in settings.manifest.models if model.enabled]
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
