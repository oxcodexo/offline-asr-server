"""Admin API for inspecting and controlling the gateway."""

from __future__ import annotations

import logging
import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request

from asr_gateway.auth import require_admin_key
from asr_gateway.errors import ApiError
from asr_gateway.job_store import JobStatus, JobStore
from asr_gateway.request_context import (
    get_job_store,
    get_metrics,
    get_recent_errors,
    get_registry,
    get_request_id,
    get_schedulers,
    get_worker_router,
)
from asr_gateway.supervisor_client import SupervisorUnavailable, WorkerStartupFailed
from asr_gateway.validation import resolve_model_reference
from asr_logging import redact_text

logger = logging.getLogger("asr_gateway.admin")

DEFAULT_ADMIN_JOB_LIMIT = 20
MAX_ADMIN_PAGE_LIMIT = 100


def _queue_fields(snapshot: dict[str, int]) -> dict[str, Any]:
    queued_sync = int(snapshot.get("queued_sync", 0))
    queued_async_chunks = int(snapshot.get("queued_async_chunks", 0))
    queued_async_jobs = int(snapshot.get("queued_async_jobs", 0))
    active_async_jobs = int(snapshot.get("active_async_jobs", 0))
    in_flight_sync = int(snapshot.get("in_flight_sync", 0))
    in_flight_async = int(snapshot.get("in_flight_async", 0))
    in_flight = int(snapshot.get("in_flight", in_flight_sync + in_flight_async))
    return {
        "queue": dict(snapshot),
        "queue_depth": {
            "sync": queued_sync,
            "async": queued_async_chunks,
            "async_jobs": queued_async_jobs,
        },
        "queued_sync": queued_sync,
        "queued_async_chunks": queued_async_chunks,
        "queued_async_jobs": queued_async_jobs,
        "active_async_jobs": active_async_jobs,
        "in_flight": in_flight,
        "in_flight_sync": in_flight_sync,
        "in_flight_async": in_flight_async,
        "worker_concurrency": int(snapshot.get("worker_concurrency", 1)),
        "max_queued_jobs": int(snapshot.get("max_queued_jobs", 0)),
        "sync_timeouts_total": int(snapshot.get("sync_timeouts_total", 0)),
        "queue_rejections_total": int(snapshot.get("queue_rejections_total", 0)),
    }


async def _model_states(request: Request) -> tuple[list[dict[str, Any]], str | None]:
    router = get_worker_router(request)
    registry = get_registry(request)
    schedulers = get_schedulers(request)
    supervisor_error: str | None = None
    statuses = {}
    try:
        workers = await router.list_workers(request_id=get_request_id(request))
    except SupervisorUnavailable as exc:
        supervisor_error = str(exc)
        workers = []
    except Exception as exc:  # pragma: no cover - defensive boundary
        supervisor_error = exc.__class__.__name__
        workers = []
    for worker_status in workers:
        statuses[worker_status.model_id] = worker_status

    snapshots = schedulers.snapshot()
    default_snapshot = {
        "worker_concurrency": 1,
        "max_queued_jobs": 0,
        "queued_sync": 0,
        "queued_async_chunks": 0,
        "queued_async_jobs": 0,
        "active_async_jobs": 0,
        "in_flight": 0,
        "in_flight_sync": 0,
        "in_flight_async": 0,
        "sync_timeouts_total": 0,
        "queue_rejections_total": 0,
    }
    entries: list[dict[str, Any]] = []
    for model in registry.enabled_models:
        status = statuses.get(model.id)
        snapshot = snapshots.get(model.id, default_snapshot)
        state = (
            status.state
            if status is not None
            else ("unhealthy" if supervisor_error is not None else "stopped")
        )
        entry: dict[str, Any] = {
            "id": model.id,
            "object": "model.worker",
            "model": model.id,
            "model_id": model.id,
            "worker_id": status.worker_id if status is not None else None,
            "adapter": status.adapter if status is not None else model.adapter,
            "runtime": status.runtime if status is not None else None,
            "state": state,
            "preload": model.preload,
            "gpu_ids": list(status.gpu_ids) if status is not None else list(model.gpu_ids),
            "container_id": status.container_id if status is not None else None,
            "address": status.address if status is not None else None,
            "active_leases": status.active_leases if status is not None else 0,
            "last_error": status.last_error if status is not None else None,
            "worker_available": status is not None,
        }
        entry.update(_queue_fields(snapshot))
        entries.append(entry)
    return entries, supervisor_error


async def _single_model_state(request: Request, model_reference: str) -> dict[str, Any]:
    model = resolve_model_reference(get_registry(request), model_reference)
    request.state.model_id = model.id
    entries, _error = await _model_states(request)
    for entry in entries:
        if entry["model_id"] == model.id:
            return entry
    raise ApiError(
        404,
        f"The model {model.id!r} does not exist or is not enabled.",
        code="model_not_found",
        param="model_id",
    )


def _serialize_admin_job(record: Any) -> dict[str, Any]:
    from asr_gateway.job_routes import serialize_job

    payload = serialize_job(record)
    # Admin listings expose summaries only; never return transcripts or audio.
    payload.pop("result", None)
    payload["owner"] = record.owner
    result = record.result
    if result is None:
        payload["result_summary"] = None
    else:
        text = result.get("text")
        segments = result.get("segments")
        payload["result_summary"] = {
            "text_length": len(text) if isinstance(text, str) else 0,
            "language": result.get("language"),
            "duration_seconds": result.get("duration_seconds"),
            "chunk_count": result.get("chunk_count"),
            "segment_count": len(segments) if isinstance(segments, list) else 0,
        }
    if record.error_code is None:
        payload["error"] = None
        payload["error_summary"] = None
    else:
        safe_message = redact_text(record.error_message or "")
        payload["error"] = {"code": record.error_code, "message": safe_message}
        payload["error_summary"] = {
            "code": record.error_code,
            "message": safe_message,
        }
    return payload


async def _perform_worker_action(
    request: Request,
    model_reference: str,
    action: str,
) -> dict[str, Any]:
    model = resolve_model_reference(get_registry(request), model_reference)
    request.state.model_id = model.id
    router = get_worker_router(request)
    request_id = get_request_id(request)
    metrics = get_metrics(request)
    was_running = False
    if action == "preload":
        try:
            workers = await router.list_workers(request_id=request_id)
        except SupervisorUnavailable:
            workers = []
        was_running = any(
            item.model_id == model.id and item.state == "running"
            for item in workers
        )
    action_started = time.perf_counter()
    try:
        if action == "preload":
            status = await router.preload_worker(model, request_id=request_id)
        else:
            status = await router.unload_worker(model, request_id=request_id)
    except WorkerStartupFailed as exc:
        if exc.code == "model_not_found":
            raise ApiError(
                404,
                exc.message,
                code="model_not_found",
                param="model_id",
            ) from None
        raise ApiError(
            503,
            f"The supervisor could not {action} model {model.id!r}: {exc.message}",
            error_type="server_error",
            code=exc.code,
            headers={"Retry-After": str(exc.retry_after)},
        ) from None
    except SupervisorUnavailable as exc:
        logger.warning(
            f"admin.{action}.failed",
            extra={
                "event": f"admin.{action}.failed",
                "model_id": model.id,
                "request_id": request_id,
                "error_code": "worker_unavailable",
                "error": str(exc),
            },
        )
        raise ApiError(
            503,
            "The worker supervisor is unavailable. Retry the request.",
            error_type="server_error",
            code="worker_unavailable",
            headers={"Retry-After": "5"},
        ) from None
    if action == "preload" and not was_running and metrics is not None:
        metrics.record_cold_start(model.id, time.perf_counter() - action_started)
    payload = status.model_dump(mode="json")
    logger.info(
        f"admin.{action}",
        extra={
            "event": f"admin.{action}",
            "model_id": model.id,
            "worker_id": status.worker_id,
            "request_id": request_id,
            "status_code": 200,
        },
    )
    return payload


def register_admin_routes(app: Any) -> None:
    admin = APIRouter(prefix="/v1/admin", dependencies=[Depends(require_admin_key)])

    @admin.get("/models")
    async def list_model_states(request: Request) -> dict[str, Any]:
        entries, supervisor_error = await _model_states(request)
        return {
            "object": "list",
            "data": entries,
            "models": entries,
            "workers": entries,
            "total": len(entries),
            "supervisor": {
                "available": supervisor_error is None,
                "error": supervisor_error,
            },
        }

    admin.add_api_route("/workers", list_model_states, methods=["GET"])
    admin.add_api_route("/state", list_model_states, methods=["GET"])

    @admin.get("/models/{model_id}")
    async def get_model_state(model_id: str, request: Request) -> dict[str, Any]:
        return await _single_model_state(request, model_id)

    admin.add_api_route("/workers/{model_id}", get_model_state, methods=["GET"])

    async def preload_model(model_id: str, request: Request) -> dict[str, Any]:
        return await _perform_worker_action(request, model_id, "preload")

    async def unload_model(model_id: str, request: Request) -> dict[str, Any]:
        return await _perform_worker_action(request, model_id, "unload")

    admin.add_api_route("/models/{model_id}/preload", preload_model, methods=["POST"])
    admin.add_api_route("/models/{model_id}/unload", unload_model, methods=["POST"])
    admin.add_api_route("/workers/{model_id}/preload", preload_model, methods=["POST"])
    admin.add_api_route("/workers/{model_id}/unload", unload_model, methods=["POST"])

    @admin.get("/jobs")
    async def list_all_jobs(
        request: Request,
        status: str | None = None,
        model: str | None = None,
        owner: str | None = None,
        api_key_label: str | None = None,
        limit: Annotated[int, Query(ge=1, le=MAX_ADMIN_PAGE_LIMIT)] = (
            DEFAULT_ADMIN_JOB_LIMIT
        ),
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        store: JobStore = get_job_store(request)
        status_filter: JobStatus | None = None
        if status is not None and status.strip():
            try:
                status_filter = JobStatus(status.strip().lower())
            except ValueError:
                allowed = ", ".join(item.value for item in JobStatus)
                raise ApiError(
                    422,
                    f"Invalid job status {status!r}. Allowed values: {allowed}.",
                    code="invalid_status",
                    param="status",
                ) from None
        model_filter: str | None = None
        if model is not None:
            stripped = model.strip()
            if stripped:
                resolved = get_registry(request).resolve(stripped)
                model_filter = resolved.id if resolved is not None else stripped
            else:
                model_filter = ""
        if (
            owner is not None
            and api_key_label is not None
            and owner != api_key_label
        ):
            raise ApiError(
                422,
                "owner and api_key_label must match when both are supplied.",
                code="invalid_filter",
                param="api_key_label",
            )
        owner_filter = owner if owner is not None else api_key_label
        records, total = store.list_jobs(
            owner=owner_filter,
            status=status_filter,
            model=model_filter,
            limit=limit,
            offset=offset,
        )
        counts = store.count_by_status(owner=owner_filter, model=model_filter)
        summary: dict[str, Any] = {
            "total": sum(counts.values()),
            "by_status": counts,
            "queued": counts.get("queued", 0),
            "running": counts.get("running", 0),
            "succeeded": counts.get("succeeded", 0),
            "failed": counts.get("failed", 0),
            "cancelled": counts.get("cancelled", 0),
        }
        return {
            "object": "list",
            "data": [_serialize_admin_job(record) for record in records],
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(records) < total,
            "filters": {
                "status": status_filter.value if status_filter is not None else None,
                "model": model_filter,
                "owner": owner_filter,
            },
            "summary": summary,
        }

    @admin.get("/errors")
    async def list_recent_errors(
        request: Request,
        limit: Annotated[int, Query(ge=1, le=MAX_ADMIN_PAGE_LIMIT)] = 50,
        model: str | None = None,
    ) -> dict[str, Any]:
        store = get_recent_errors(request)
        if store is None:
            return {
                "object": "list",
                "data": [],
                "errors": [],
                "total": 0,
                "count": 0,
                "limit": limit,
            }
        entries = store.snapshot()
        if model is not None:
            model_filter = model.strip()
            if model_filter:
                resolved = get_registry(request).resolve(model_filter)
                if resolved is not None:
                    model_filter = resolved.id
                entries = [
                    entry
                    for entry in entries
                    if entry.get("model_id") == model_filter
                ]
        total = len(entries)
        selected = entries[:limit]
        return {
            "object": "list",
            "data": selected,
            "errors": selected,
            "total": total,
            "count": len(selected),
            "limit": limit,
        }

    app.include_router(admin)


__all__ = ["register_admin_routes"]
