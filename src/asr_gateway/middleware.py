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
            logger.exception(
                "request.failed", extra=request_log_extra(request, "request.failed")
            )
            response = internal_error_response()

        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        response.headers["X-Request-ID"] = request_id
        log_extra = request_log_extra(request, "request.completed")
        log_extra.update(
            {
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "api_key_label": getattr(request.state, "api_key_label", None),
                "model_id": getattr(request.state, "model_id", None),
                "worker_id": getattr(request.state, "worker_id", None),
            }
        )
        logger.info("request.completed", extra=log_extra)
        return response
