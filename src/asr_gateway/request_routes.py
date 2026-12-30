"""HTTP routes and cancellation semantics for tracked sync requests."""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Query, Request

from asr_gateway.audit import AuditService
from asr_gateway.auth import require_api_key
from asr_gateway.config import ApiPrincipal
from asr_gateway.errors import ApiError
from asr_gateway.metrics import Metrics
from asr_gateway.request_context import (
    get_audit_service,
    get_metrics,
    get_registry,
    get_request_store,
    get_schedulers,
    get_settings,
)
from asr_gateway.request_store import (
    TERMINAL_STATUSES,
    RequestRecord,
    RequestStatus,
    RequestStore,
    serialize_request,
)


def request_not_found() -> ApiError:
    return ApiError(
        404,
        "The requested request does not exist.",
        code="request_not_found",
        param="request_id",
    )


def request_cancelled_error() -> ApiError:
    return ApiError(
        409,
        "The request was cancelled.",
        code="request_cancelled",
    )


def _request_for_principal(
    record_store: RequestStore, request_id: str, principal: ApiPrincipal
) -> RequestRecord | None:
    return record_store.get_request_for_key(
        request_id,
        owner_key_id=principal.key_id,
        owner_label=principal.label,
    )


def _record_audit(
    audit: AuditService,
    *,
    actor_label: str | None,
    session_id: str | None,
    record: RequestRecord,
    outcome: str,
    work_may_continue: bool,
) -> None:
    audit.record(
        actor_label=actor_label,
        session_id=session_id,
        action="requests.cancel",
        target=record.request_id,
        outcome="success",
        detail={
            "model": record.model,
            "outcome": outcome,
            "work_may_continue": work_may_continue,
        },
    )


def apply_request_cancellation(
    request: Request,
    record: RequestRecord,
    *,
    actor_label: str | None,
    session_id: str | None = None,
) -> RequestRecord:
    """Apply cancellation semantics to a tracked sync request.

    Queued work is removed from the scheduler and marked cancelled immediately.
    An in-flight worker call cannot be force-stopped, so it keeps running with
    ``cancel_requested`` set and explicit ``work_may_continue`` semantics until
    it settles as cancelled.
    """

    if record.status in {RequestStatus(s) for s in TERMINAL_STATUSES}:
        return record
    settings = get_settings(request)
    retention_seconds = settings.gateway.jobs.retention_seconds
    manager = getattr(request.app.state, "job_manager", None)
    now = float(manager.now() if manager is not None else request.app.state.clock())
    store = get_request_store(request)
    scheduler = get_schedulers(request).get(record.model)
    audit = get_audit_service(request)
    metrics: Metrics | None = get_metrics(request)

    if record.status is RequestStatus.QUEUED:
        action = scheduler.cancel_sync(record.request_id) if scheduler else "unchanged"
        if action == "work_may_continue":
            updated, changed = store.mark_cancel_requested(record.request_id, now=now)
            current = updated or record
            if changed and metrics is not None:
                metrics.record_sync_request_cancellation(record.model, "work_may_continue")
            _record_audit(
                audit,
                actor_label=actor_label,
                session_id=session_id,
                record=current,
                outcome="work_may_continue",
                work_may_continue=True,
            )
            return current
        updated, transitioned = store.settle_cancelled(
            record.request_id, now=now, retention_seconds=retention_seconds
        )
        current = updated or record
        if transitioned and metrics is not None:
            metrics.record_sync_request_cancellation(record.model, "cancelled")
            metrics.record_sync_request(record.model, "cancelled")
        _record_audit(
            audit,
            actor_label=actor_label,
            session_id=session_id,
            record=current,
            outcome="cancelled",
            work_may_continue=False,
        )
        return current

    updated, changed = store.mark_cancel_requested(record.request_id, now=now)
    current = updated or record
    if changed and metrics is not None:
        metrics.record_sync_request_cancellation(record.model, "work_may_continue")
    _record_audit(
        audit,
        actor_label=actor_label,
        session_id=session_id,
        record=current,
        outcome="work_may_continue",
        work_may_continue=True,
    )
    return current


def register_request_routes(v1: APIRouter) -> None:
    @v1.get("/requests")
    async def list_requests(
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
        status: str | None = None,
        model: str | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        store = get_request_store(request)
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
        if principal.key_id is not None:
            records, total = store.list_requests(
                owner_key_id=principal.key_id,
                owner_label=principal.label,
                status=status_filter,
                model=model_filter,
                limit=limit,
                offset=offset,
            )
        else:
            records, total = store.list_requests(
                owner=principal.label,
                status=status_filter,
                model=model_filter,
                limit=limit,
                offset=offset,
            )
        return {
            "object": "list",
            "data": [serialize_request(record) for record in records],
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(records) < total,
        }

    @v1.get("/requests/{request_id}")
    async def get_request(
        request_id: str,
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
    ) -> dict[str, Any]:
        record = _request_for_principal(get_request_store(request), request_id, principal)
        if record is None:
            raise request_not_found()
        return serialize_request(record)

    @v1.post("/requests/{request_id}/cancel")
    async def cancel_request(
        request_id: str,
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
    ) -> dict[str, Any]:
        record = _request_for_principal(get_request_store(request), request_id, principal)
        if record is None:
            raise request_not_found()
        updated = apply_request_cancellation(
            request,
            record,
            actor_label=principal.label,
        )
        return serialize_request(updated)


__all__ = [
    "apply_request_cancellation",
    "register_request_routes",
    "request_cancelled_error",
    "request_not_found",
]
