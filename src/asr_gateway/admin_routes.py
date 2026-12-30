"""Admin API for inspecting and controlling the gateway."""

from __future__ import annotations

import json
import logging
import time
from contextlib import suppress
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request, Response
from starlette.datastructures import UploadFile as StarletteUploadFile

from asr_gateway.api_catalog import build_api_catalog
from asr_gateway.auth import require_admin_key
from asr_gateway.capabilities import tasks_for_capabilities
from asr_gateway.catalog import CatalogError, parse_import_toml
from asr_gateway.errors import ApiError
from asr_gateway.job_store import TERMINAL_STATUSES, JobStatus, JobStore
from asr_gateway.keys import DEFAULT_ROTATION_GRACE_SECONDS, KeyError_
from asr_gateway.request_context import (
    get_audit_service,
    get_capability_resolver,
    get_catalog_service,
    get_job_manager,
    get_job_store,
    get_key_service,
    get_metrics,
    get_recent_errors,
    get_registry,
    get_request_id,
    get_request_store,
    get_schedulers,
    get_settings,
    get_worker_router,
)
from asr_gateway.request_routes import apply_request_cancellation
from asr_gateway.request_store import (
    RequestStatus,
    RequestStore,
    serialize_request,
)
from asr_gateway.streaming import model_streaming_payload, streaming_limits_payload
from asr_gateway.supervisor_client import SupervisorUnavailable, WorkerStartupFailed
from asr_gateway.validation import resolve_model_reference
from asr_logging import redact_text

logger = logging.getLogger("asr_gateway.admin")

DEFAULT_ADMIN_JOB_LIMIT = 20
MAX_ADMIN_PAGE_LIMIT = 100
MAX_AUDIT_PAGE_LIMIT = 200
MAX_IMPORT_BYTES = 1024 * 1024


def _admin_actor(request: Request) -> str | None:
    return getattr(request.state, "admin_actor", None)


def _admin_session(request: Request) -> str | None:
    return getattr(request.state, "admin_session_id", None)


def _audit(
    request: Request,
    action: str,
    *,
    target: str | None = None,
    outcome: str = "success",
    detail: dict[str, Any] | None = None,
) -> None:
    get_audit_service(request).record(
        actor_label=_admin_actor(request),
        session_id=_admin_session(request),
        action=action,
        target=target,
        outcome=outcome,
        detail=detail,
    )


def _catalog_api_error(exc: CatalogError) -> ApiError:
    headers = {"Retry-After": "5"} if exc.status_code == 503 else {}
    return ApiError(
        exc.status_code,
        exc.message,
        error_type="server_error"
        if exc.status_code >= 500
        else "invalid_request_error",
        code=exc.code,
        headers=headers,
    )


def _key_api_error(exc: KeyError_) -> ApiError:
    status = 404 if exc.code == "key_not_found" else 422
    if exc.code == "key_revoked":
        status = 409
    return ApiError(status, exc.message, code=exc.code)


async def _json_body(request: Request, *, allow_empty: bool = True) -> dict[str, Any]:
    raw = await request.body()
    if not raw.strip():
        if allow_empty:
            return {}
        raise ApiError(422, "A JSON request body is required.", code="invalid_request")
    try:
        payload = json.loads(raw)
    except ValueError:
        raise ApiError(
            422, "The request body must be valid JSON.", code="invalid_request"
        ) from None
    if not isinstance(payload, dict):
        raise ApiError(
            422, "The JSON request body must be an object.", code="invalid_request"
        )
    return payload


def _bool_value(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "on", "yes"}
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _parse_time_filter(value: str | None, *, name: str) -> float | None:
    if value is None or not value.strip():
        return None
    raw = value.strip()
    try:
        return float(raw)
    except ValueError:
        pass
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        raise ApiError(
            422,
            f"{name} must be an epoch timestamp or ISO-8601 timestamp.",
            code="invalid_filter",
            param=name,
        ) from None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC).timestamp()


async def _read_import_manifest(request: Request) -> tuple[str, bool]:
    """Return (TOML text, apply_toggles) from multipart, JSON, or raw TOML."""

    content_type = (
        (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    )
    if content_type == "multipart/form-data":
        form = await request.form()
        apply_toggles = _bool_value(form.get("apply_toggles"))
        upload = form.get("file")
        if isinstance(upload, StarletteUploadFile):
            raw = await upload.read(MAX_IMPORT_BYTES + 1)
            await upload.close()
            if len(raw) > MAX_IMPORT_BYTES:
                raise ApiError(
                    413,
                    "The uploaded model manifest is too large.",
                    code="payload_too_large",
                )
            return raw.decode("utf-8", errors="replace"), apply_toggles
        text = form.get("toml") or form.get("manifest")
        if isinstance(text, str) and text.strip():
            return text, apply_toggles
        raise ApiError(
            422,
            "Upload a models TOML file in the 'file' field or provide 'toml' text.",
            code="missing_manifest",
        )
    if content_type in {"text/plain", "application/toml", "application/x-toml"}:
        raw = await request.body()
        if len(raw) > MAX_IMPORT_BYTES:
            raise ApiError(
                413,
                "The uploaded model manifest is too large.",
                code="payload_too_large",
            )
        return raw.decode("utf-8", errors="replace"), False
    payload = await _json_body(request, allow_empty=False)
    apply_toggles = _bool_value(payload.get("apply_toggles"))
    toml_value = payload.get("toml", payload.get("manifest"))
    if isinstance(toml_value, str) and toml_value.strip():
        return toml_value, apply_toggles
    raise ApiError(
        422,
        "Provide the model manifest as a TOML string in the 'toml' field.",
        code="missing_manifest",
    )


def _key_record_public(request: Request, record: Any) -> dict[str, Any]:
    clock = getattr(request.app.state, "clock", time.time)
    return dict(record.public_dict(float(clock())))


def _resolve_catalog_model_id(request: Request, reference: str) -> str:
    """Resolve an exact model ID or alias against the stored catalog."""

    service = get_catalog_service(request)
    stripped = reference.strip()
    for model in service.store.list_models():
        if model.id == stripped:
            return model.id
        aliases = model.definition.get("aliases") or []
        if stripped in aliases:
            return model.id
    raise ApiError(
        404,
        f"The model {reference!r} does not exist in the catalog.",
        code="model_not_found",
        param="model_id",
    )


async def _overview_payload(request: Request) -> dict[str, Any]:
    service = get_catalog_service(request)
    key_service = get_key_service(request)
    audit_service = get_audit_service(request)
    store = get_job_store(request)
    catalog_overview = service.overview()
    clock = float(getattr(request.app.state, "clock", time.time)())
    key_counts = {
        "total": 0,
        "active": 0,
        "rotation_grace": 0,
        "expired": 0,
        "revoked": 0,
    }
    for record in key_service.list():
        key_counts["total"] += 1
        status = record.status(clock)
        key_counts[status] = key_counts.get(status, 0) + 1
    if store.exists():
        jobs = store.count_by_status()
    else:
        jobs = {
            "queued": 0,
            "running": 0,
            "succeeded": 0,
            "failed": 0,
            "cancelled": 0,
        }
    request_store = getattr(request.app.state, "request_store", None)
    if isinstance(request_store, RequestStore):
        requests_by_status = request_store.count_by_status()
    else:
        requests_by_status = {
            "queued": 0,
            "running": 0,
            "succeeded": 0,
            "failed": 0,
            "cancelled": 0,
        }
    entries, supervisor_error = await _model_states(request)
    payload: dict[str, Any] = {
        "object": "overview",
        "models": catalog_overview["models"],
        "catalog": catalog_overview["catalog"],
        "keys": key_counts,
        "jobs": {
            "total": sum(jobs.values()),
            "by_status": jobs,
            **{
                name: jobs.get(name, 0)
                for name in ("queued", "running", "succeeded", "failed", "cancelled")
            },
        },
        "requests": {
            "total": sum(requests_by_status.values()),
            "by_status": requests_by_status,
            **{
                name: requests_by_status.get(name, 0)
                for name in ("queued", "running", "succeeded", "failed", "cancelled")
            },
        },
        "runtime": entries,
        "supervisor": {
            "available": supervisor_error is None,
            "error": supervisor_error,
        },
        "legacy_notice": audit_service.legacy_notice(),
    }
    return payload


async def _cancel_admin_job(request: Request, job_id: str) -> dict[str, Any]:
    manager = get_job_manager(request)
    store = get_job_store(request)
    settings = get_settings(request)
    if store.get_job(job_id) is None:
        raise ApiError(
            404,
            "The requested job does not exist.",
            code="job_not_found",
            param="job_id",
        )
    outcome = store.cancel_job(
        job_id,
        now=manager.now(),
        retention_seconds=settings.gateway.jobs.retention_seconds,
    )
    if outcome is None:
        raise ApiError(
            404,
            "The requested job does not exist.",
            code="job_not_found",
            param="job_id",
        )
    if outcome.action == "queued_cancelled":
        manager.on_job_cancelled(job_id, queued=True)
        manager.discard_job_directory(job_id)
    elif outcome.action == "cancel_requested":
        manager.on_job_cancelled(job_id, queued=False)
        await manager.abort_job(job_id)
        current = store.get_job(job_id)
        if current is not None and current.status not in TERMINAL_STATUSES:
            with suppress(Exception):
                store.transition(
                    job_id,
                    JobStatus.CANCELLED,
                    now=manager.now(),
                    expires_at=manager.now() + settings.gateway.jobs.retention_seconds,
                )
        manager.discard_job_directory(job_id)
    final = store.get_job(job_id)
    return _serialize_admin_job(final if final is not None else outcome.job)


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
    enabled_models = registry.enabled_models
    resolved = await get_capability_resolver(request).resolve_many(enabled_models)
    streaming_limits = streaming_limits_payload(get_settings(request))
    entries: list[dict[str, Any]] = []
    for model in enabled_models:
        status = statuses.get(model.id)
        snapshot = snapshots.get(model.id, default_snapshot)
        effective = resolved[model.id]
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
            "gpu_ids": list(status.gpu_ids)
            if status is not None
            else list(model.gpu_ids),
            "container_id": status.container_id if status is not None else None,
            "address": status.address if status is not None else None,
            "active_leases": status.active_leases if status is not None else 0,
            "last_error": status.last_error if status is not None else None,
            "worker_available": status is not None,
            "languages": list(effective.languages),
            "capabilities": dict(effective.capabilities),
            "tasks": tasks_for_capabilities(effective.capabilities),
            "streaming": model_streaming_payload(
                effective.capabilities, limits=streaming_limits
            ),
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
            item.model_id == model.id and item.state == "running" for item in workers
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

    @admin.get("/overview")
    async def get_overview(request: Request) -> dict[str, Any]:
        return await _overview_payload(request)

    @admin.get("/catalog")
    async def get_api_catalog(request: Request) -> dict[str, Any]:
        service = get_catalog_service(request)
        base_url = str(request.base_url).rstrip("/")
        return build_api_catalog(
            base_url=base_url,
            model_data=service.all_model_views(),
            key_count=len(get_key_service(request).list()),
            public_docs_enabled=get_settings(request).gateway.expose_docs,
        )

    # -- model catalog ----------------------------------------------------

    @admin.get("/models/catalog")
    async def list_catalog_models(request: Request) -> dict[str, Any]:
        service = get_catalog_service(request)
        models = service.all_model_views()
        return {
            "object": "list",
            "data": models,
            "models": models,
            "total": len(models),
            "catalog": {
                "generation": service.store.catalog_generation(),
                "sync": service.sync_state.public_dict(),
            },
        }

    @admin.get("/models/catalog/{model_id}")
    async def get_catalog_model(model_id: str, request: Request) -> dict[str, Any]:
        service = get_catalog_service(request)
        stored = next(
            (
                model
                for model in service.store.list_models()
                if model.id == model_id
                or model_id in (model.definition.get("aliases") or [])
            ),
            None,
        )
        if stored is not None:
            return service.model_view(stored)
        invalid = service.invalid_discovery_entry(model_id)
        if invalid is not None:
            return invalid
        raise ApiError(
            404,
            f"The model {model_id!r} does not exist in the catalog.",
            code="model_not_found",
            param="model_id",
        )

    @admin.get("/models/discovery")
    async def get_model_discovery(request: Request) -> dict[str, Any]:
        return get_catalog_service(request).discovery_state()

    @admin.post("/models/rescan")
    async def rescan_models(request: Request) -> dict[str, Any]:
        try:
            return await get_catalog_service(request).rescan_models(
                actor_label=_admin_actor(request),
                session_id=_admin_session(request),
                reason="rescan",
                audit=True,
            )
        except CatalogError as exc:
            raise _catalog_api_error(exc) from None

    async def _preview_import(request: Request) -> dict[str, Any]:
        raw_toml, apply_toggles = await _read_import_manifest(request)
        try:
            incoming = parse_import_toml(raw_toml)
        except CatalogError as exc:
            raise _catalog_api_error(exc) from None
        except Exception as exc:
            raise ApiError(
                422,
                f"The model manifest could not be parsed: {exc}",
                code="invalid_manifest",
            ) from None
        preview = get_catalog_service(request).preview_import(
            incoming, apply_toggles=apply_toggles
        )
        payload = preview.public_dict()
        payload["apply_toggles"] = apply_toggles
        return payload

    @admin.post("/models/import/preview")
    async def preview_models_import(request: Request) -> dict[str, Any]:
        return await _preview_import(request)

    @admin.post("/models/import/apply")
    async def apply_models_import(request: Request) -> dict[str, Any]:
        raw_toml, apply_toggles = await _read_import_manifest(request)
        try:
            incoming = parse_import_toml(raw_toml)
        except CatalogError as exc:
            _audit(
                request,
                "models.import",
                target="models.toml",
                outcome="failure",
                detail={"error": exc.message},
            )
            raise _catalog_api_error(exc) from None
        except Exception as exc:
            _audit(
                request,
                "models.import",
                target="models.toml",
                outcome="failure",
                detail={"error": "invalid TOML"},
            )
            raise ApiError(
                422,
                f"The model manifest could not be parsed: {exc}",
                code="invalid_manifest",
            ) from None
        try:
            return await get_catalog_service(request).apply_import(
                incoming,
                apply_toggles=apply_toggles,
                actor_label=_admin_actor(request),
                session_id=_admin_session(request),
            )
        except CatalogError as exc:
            raise _catalog_api_error(exc) from None

    @admin.post("/models/{model_id}/enable")
    async def enable_model(model_id: str, request: Request) -> dict[str, Any]:
        resolved = _resolve_catalog_model_id(request, model_id)
        request.state.model_id = resolved
        try:
            return await get_catalog_service(request).enable_model(
                resolved,
                actor_label=_admin_actor(request),
                session_id=_admin_session(request),
            )
        except CatalogError as exc:
            raise _catalog_api_error(exc) from None

    async def _disable_model_action(
        request: Request, model_id: str, *, force: bool
    ) -> dict[str, Any]:
        resolved = _resolve_catalog_model_id(request, model_id)
        request.state.model_id = resolved
        service = get_catalog_service(request)
        try:
            if force:
                return await service.disable_model(
                    resolved,
                    force=True,
                    actor_label=_admin_actor(request),
                    session_id=_admin_session(request),
                )
            return await service.disable_model(
                resolved,
                force=False,
                actor_label=_admin_actor(request),
                session_id=_admin_session(request),
            )
        except CatalogError as exc:
            raise _catalog_api_error(exc) from None

    @admin.post("/models/{model_id}/disable")
    async def disable_model(model_id: str, request: Request) -> dict[str, Any]:
        payload = await _json_body(request)
        force = _bool_value(payload.get("force"))
        return await _disable_model_action(request, model_id, force=force)

    @admin.post("/models/{model_id}/force-stop")
    async def force_stop_model(model_id: str, request: Request) -> dict[str, Any]:
        return await _disable_model_action(request, model_id, force=True)

    @admin.delete("/models/{model_id}")
    async def delete_model(model_id: str, request: Request) -> dict[str, Any]:
        service = get_catalog_service(request)
        resolved = model_id.strip()
        for model in service.store.list_models():
            if model.id == resolved:
                break
            aliases = model.definition.get("aliases") or []
            if resolved in aliases:
                resolved = model.id
                break
        request.state.model_id = resolved
        try:
            return await service.remove_model(
                resolved,
                actor_label=_admin_actor(request),
                session_id=_admin_session(request),
            )
        except CatalogError as exc:
            raise _catalog_api_error(exc) from None

    # -- API keys ---------------------------------------------------------

    @admin.get("/keys")
    async def list_keys(request: Request) -> dict[str, Any]:
        key_service = get_key_service(request)
        records = key_service.list()
        return {
            "object": "list",
            "data": [_key_record_public(request, record) for record in records],
            "total": len(records),
            "legacy_notice": get_audit_service(request).legacy_notice(),
        }

    @admin.post("/keys", status_code=201)
    async def create_key(request: Request) -> dict[str, Any]:
        payload = await _json_body(request, allow_empty=False)
        key_service = get_key_service(request)
        try:
            record, token = key_service.create(
                label=payload.get("label"),
                allowed_models=payload.get("allowed_models"),
                rate_limit_per_minute=payload.get("rate_limit_per_minute"),
                expires_at=payload.get("expires_at"),
                actor_label=_admin_actor(request),
            )
        except KeyError_ as exc:
            _audit(
                request,
                "keys.create",
                target=None,
                outcome="failure",
                detail={"error": exc.message},
            )
            raise _key_api_error(exc) from None
        public = _key_record_public(request, record)
        public["key"] = token
        _audit(
            request,
            "keys.create",
            target=record.id,
            detail={
                "label": record.label,
                "allowed_models": record.allowed_models,
                "rate_limit_per_minute": record.rate_limit_per_minute,
                "expires_at": record.expires_at,
            },
        )
        return public

    @admin.get("/keys/{key_id}")
    async def get_key(key_id: str, request: Request) -> dict[str, Any]:
        try:
            record = get_key_service(request).get(key_id)
        except KeyError_ as exc:
            raise _key_api_error(exc) from None
        return _key_record_public(request, record)

    @admin.patch("/keys/{key_id}")
    async def edit_key(key_id: str, request: Request) -> dict[str, Any]:
        payload = await _json_body(request, allow_empty=True)
        kwargs: dict[str, Any] = {}
        for name in ("label", "allowed_models", "rate_limit_per_minute", "expires_at"):
            if name in payload:
                kwargs[name] = payload[name]
        key_service = get_key_service(request)
        try:
            record = key_service.edit(
                key_id, actor_label=_admin_actor(request), **kwargs
            )
        except KeyError_ as exc:
            _audit(
                request,
                "keys.edit",
                target=key_id,
                outcome="failure",
                detail={"error": exc.message},
            )
            raise _key_api_error(exc) from None
        _audit(
            request,
            "keys.edit",
            target=key_id,
            detail={
                "fields": sorted(kwargs),
                "label": record.label,
                "allowed_models": record.allowed_models,
                "rate_limit_per_minute": record.rate_limit_per_minute,
                "expires_at": record.expires_at,
            },
        )
        return _key_record_public(request, record)

    @admin.post("/keys/{key_id}/rotate")
    async def rotate_key(key_id: str, request: Request) -> dict[str, Any]:
        payload = await _json_body(request, allow_empty=True)
        grace = payload.get("grace_seconds", DEFAULT_ROTATION_GRACE_SECONDS)
        key_service = get_key_service(request)
        try:
            record, token = key_service.rotate(
                key_id, grace_seconds=grace, actor_label=_admin_actor(request)
            )
        except KeyError_ as exc:
            _audit(
                request,
                "keys.rotate",
                target=key_id,
                outcome="failure",
                detail={"error": exc.message},
            )
            raise _key_api_error(exc) from None
        public = _key_record_public(request, record)
        public["key"] = token
        _audit(
            request,
            "keys.rotate",
            target=key_id,
            detail={
                "grace_seconds": grace,
                "grace_until": record.previous_valid_until,
                "previous_last4": record.previous_last4,
            },
        )
        return public

    @admin.post("/keys/{key_id}/revoke-rotation")
    async def revoke_key_rotation(key_id: str, request: Request) -> dict[str, Any]:
        try:
            record = get_key_service(request).revoke_rotation(key_id)
        except KeyError_ as exc:
            _audit(
                request,
                "keys.revoke_rotation",
                target=key_id,
                outcome="failure",
                detail={"error": exc.message},
            )
            raise _key_api_error(exc) from None
        _audit(request, "keys.revoke_rotation", target=key_id)
        return _key_record_public(request, record)

    async def _revoke_key_action(
        request: Request, key_id: str, *, cancel_jobs: bool, reason: str | None
    ) -> dict[str, Any]:
        key_service = get_key_service(request)
        try:
            record = key_service.revoke(
                key_id, actor_label=_admin_actor(request), reason=reason
            )
        except KeyError_ as exc:
            _audit(
                request,
                "keys.revoke",
                target=key_id,
                outcome="failure",
                detail={"error": exc.message},
            )
            raise _key_api_error(exc) from None
        cancelled = 0
        if cancel_jobs:
            try:
                cancelled = await get_catalog_service(request).cancel_jobs_for_key(
                    key_id
                )
            except Exception:
                logger.exception(
                    "admin.keys.cancel_jobs_failed", extra={"key_id": key_id}
                )
        _audit(
            request,
            "keys.revoke",
            target=key_id,
            detail={
                "cancel_jobs": cancel_jobs,
                "cancelled_jobs": cancelled,
                "reason": reason,
            },
        )
        public = _key_record_public(request, record)
        public["cancelled_jobs"] = cancelled
        return public

    @admin.post("/keys/{key_id}/revoke")
    async def revoke_key(key_id: str, request: Request) -> dict[str, Any]:
        payload = await _json_body(request, allow_empty=True)
        cancel_jobs = _bool_value(payload.get("cancel_jobs"))
        reason = payload.get("reason")
        return await _revoke_key_action(
            request,
            key_id,
            cancel_jobs=cancel_jobs,
            reason=reason if isinstance(reason, str) else None,
        )

    @admin.delete("/keys/{key_id}")
    async def delete_key(
        key_id: str,
        request: Request,
        cancel_jobs: bool = False,
        reason: str | None = None,
    ) -> dict[str, Any]:
        return await _revoke_key_action(
            request, key_id, cancel_jobs=cancel_jobs, reason=reason
        )

    @admin.post("/keys/legacy-notice/ack")
    async def acknowledge_legacy_notice(request: Request) -> dict[str, Any]:
        get_audit_service(request).acknowledge_legacy_notice()
        _audit(request, "keys.legacy_notice_ack")
        return {"object": "legacy_key_notice", "acknowledged": True}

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
        if owner is not None and api_key_label is not None and owner != api_key_label:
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

    @admin.post("/jobs/{job_id}/cancel")
    async def cancel_admin_job(job_id: str, request: Request) -> dict[str, Any]:
        request.state.job_id = job_id
        try:
            result = await _cancel_admin_job(request, job_id)
        except ApiError as exc:
            if exc.status_code == 404:
                _audit(
                    request,
                    "jobs.cancel",
                    target=job_id,
                    outcome="failure",
                    detail={"error": exc.code},
                )
            raise
        _audit(request, "jobs.cancel", target=job_id)
        return result

    @admin.delete("/jobs/{job_id}", status_code=204)
    async def delete_admin_job(job_id: str, request: Request) -> Response:
        request.state.job_id = job_id
        store = get_job_store(request)
        manager = get_job_manager(request)
        record = store.get_job(job_id)
        if record is None:
            _audit(
                request,
                "jobs.delete",
                target=job_id,
                outcome="failure",
                detail={"error": "job_not_found"},
            )
            raise ApiError(
                404,
                "The requested job does not exist.",
                code="job_not_found",
                param="job_id",
            )
        await manager.abort_job(job_id)
        manager.discard_job_directory(job_id)
        deleted = store.delete_job(job_id)
        if deleted is None:
            raise ApiError(
                404,
                "The requested job does not exist.",
                code="job_not_found",
                param="job_id",
            )
        _audit(
            request,
            "jobs.delete",
            target=job_id,
            detail={"status": record.status.value, "owner": record.owner},
        )
        return Response(status_code=204)

    @admin.get("/requests")
    async def list_all_requests(
        request: Request,
        status: str | None = None,
        model: str | None = None,
        owner: str | None = None,
        api_key_label: str | None = None,
        request_id: str | None = None,
        search: str | None = None,
        limit: Annotated[int, Query(ge=1, le=MAX_ADMIN_PAGE_LIMIT)] = (
            DEFAULT_ADMIN_JOB_LIMIT
        ),
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        store: RequestStore = get_request_store(request)
        status_filter: RequestStatus | None = None
        if status is not None and status.strip():
            try:
                status_filter = RequestStatus(status.strip().lower())
            except ValueError:
                allowed = ", ".join(item.value for item in RequestStatus)
                raise ApiError(
                    422,
                    f"Invalid request status {status!r}. Allowed values: {allowed}.",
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
        search_filter = search.strip() if search is not None and search.strip() else None
        request_id_filter = (
            request_id.strip() if request_id is not None and request_id.strip() else None
        )
        records, total = store.list_requests(
            owner=owner_filter,
            status=status_filter,
            model=model_filter,
            request_id=request_id_filter,
            search=search_filter,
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
            "data": [
                serialize_request(record, admin=True) for record in records
            ],
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(records) < total,
            "filters": {
                "status": status_filter.value if status_filter is not None else None,
                "model": model_filter,
                "owner": owner_filter,
                "request_id": request_id_filter,
                "search": search_filter,
            },
            "summary": summary,
        }

    @admin.get("/requests/{request_id}")
    async def get_admin_request(request_id: str, request: Request) -> dict[str, Any]:
        record = get_request_store(request).get_request(request_id)
        if record is None:
            raise ApiError(
                404,
                "The requested request does not exist.",
                code="request_not_found",
                param="request_id",
            )
        return serialize_request(record, admin=True)

    @admin.post("/requests/{request_id}/cancel")
    async def cancel_admin_request(request_id: str, request: Request) -> dict[str, Any]:
        store = get_request_store(request)
        record = store.get_request(request_id)
        if record is None:
            _audit(
                request,
                "requests.cancel",
                target=request_id,
                outcome="failure",
                detail={"error": "request_not_found"},
            )
            raise ApiError(
                404,
                "The requested request does not exist.",
                code="request_not_found",
                param="request_id",
            )
        updated = apply_request_cancellation(
            request,
            record,
            actor_label=_admin_actor(request),
            session_id=_admin_session(request),
        )
        return serialize_request(updated, admin=True)

    @admin.get("/audit")
    async def list_audit(
        request: Request,
        action: str | None = None,
        actor_label: str | None = None,
        actor: str | None = None,
        target: str | None = None,
        outcome: str | None = None,
        since: str | None = None,
        until: str | None = None,
        limit: Annotated[int, Query(ge=1, le=MAX_AUDIT_PAGE_LIMIT)] = 50,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        actor_filter = actor_label if actor_label is not None else actor
        records, total = get_audit_service(request).list(
            action=action or None,
            actor_label=actor_filter or None,
            target=target or None,
            outcome=outcome or None,
            since=_parse_time_filter(since, name="since"),
            until=_parse_time_filter(until, name="until"),
            limit=limit,
            offset=offset,
        )
        data = [record.public_dict() for record in records]
        return {
            "object": "list",
            "data": data,
            "audit": data,
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(records) < total,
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
                    entry for entry in entries if entry.get("model_id") == model_filter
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
