"""Request ID correlation and structured request logging."""

from __future__ import annotations

import logging
import re
import time
import uuid

from fastapi import FastAPI, Request
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from asr_gateway.errors import internal_error_response
from asr_gateway.metrics import metric_endpoint_label
from asr_gateway.observability import RecentErrorStore
from asr_gateway.request_context import request_log_extra

logger = logging.getLogger("asr_gateway.http")

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")


def install_request_context_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def request_context(
        request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        incoming_request_id = request.headers.get("x-request-id")
        if incoming_request_id and REQUEST_ID_PATTERN.fullmatch(incoming_request_id):
            request_id = incoming_request_id
        else:
            request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        logger.info("request.started", extra=request_log_extra(request, "request.started"))
        try:
            response = await call_next(request)
        except Exception:
            request.state.error_code = "internal_error"
            request.state.error_type = "server_error"
            request.state.error_message = "Internal server error."
            logger.exception(
                "request.failed", extra=request_log_extra(request, "request.failed")
            )
            response = internal_error_response()

        duration_seconds = time.perf_counter() - started
        duration_ms = round(duration_seconds * 1000, 3)
        response.headers["X-Request-ID"] = request_id
        error_code = getattr(request.state, "error_code", None)
        error_type = getattr(request.state, "error_type", None)
        error_message = getattr(request.state, "error_message", None)
        log_extra = request_log_extra(request, "request.completed")
        log_extra.update(
            {
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "api_key_label": getattr(request.state, "api_key_label", None),
                "model_id": getattr(request.state, "model_id", None),
                "worker_id": getattr(request.state, "worker_id", None),
                "job_id": getattr(request.state, "job_id", None),
                "error_code": error_code,
                "error_type": error_type,
            }
        )
        logger.info("request.completed", extra=log_extra)

        metrics = getattr(request.app.state, "metrics", None)
        if metrics is not None:
            metrics.observe_http_request(
                endpoint=metric_endpoint_label(request.scope.get("route")),
                model=getattr(request.state, "model_id", None) or "none",
                status=response.status_code,
                duration_seconds=duration_seconds,
            )

        recent_errors = getattr(request.app.state, "recent_errors", None)
        if isinstance(recent_errors, RecentErrorStore) and response.status_code >= 400:
            recent_errors.add(
                code=error_code or _default_error_code(response.status_code),
                message=error_message or f"HTTP {response.status_code}",
                model_id=getattr(request.state, "model_id", None),
                job_id=getattr(request.state, "job_id", None),
                request_id=request_id,
            )
        return response


def _default_error_code(status_code: int) -> str:
    if status_code == 404:
        return "not_found"
    if status_code >= 500:
        return "internal_error"
    return "http_error"
