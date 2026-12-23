"""OpenAI-style API errors and exception handlers."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from asr_contracts.http import http_error_code


class ApiError(Exception):
    def __init__(
        self,
        status_code: int,
        message: str,
        *,
        error_type: str = "invalid_request_error",
        code: str | None = None,
        param: str | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message
        self.error_type = error_type
        self.code = code
        self.param = param
        self.headers = headers or {}


def error_envelope(
    message: str,
    *,
    error_type: str,
    code: str | None,
    param: str | None,
) -> dict[str, Any]:
    return {
        "error": {
            "message": message,
            "type": error_type,
            "param": param,
            "code": code,
        }
    }


def internal_error_response() -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content=error_envelope(
            "Internal server error.",
            error_type="server_error",
            code="internal_error",
            param=None,
        ),
    )


def install_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ApiError)
    async def api_error_handler(request: Request, exc: ApiError) -> JSONResponse:
        request.state.error_code = exc.code
        request.state.error_type = exc.error_type
        request.state.error_message = exc.message
        return JSONResponse(
            status_code=exc.status_code,
            content=error_envelope(
                exc.message,
                error_type=exc.error_type,
                code=exc.code,
                param=exc.param,
            ),
            headers=exc.headers,
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        errors = exc.errors()
        first = errors[0] if errors else None
        location = ""
        message = "Invalid request."
        if first is not None:
            location = ".".join(
                str(part) for part in first.get("loc", ()) if part not in {"body", "query", "path"}
            )
            detail = str(first.get("msg", "invalid value"))
            if location:
                message = f"Invalid request: {location}: {detail}"
            else:
                message = f"Invalid request: {detail}"
        request.state.error_code = "invalid_request"
        request.state.error_type = "invalid_request_error"
        request.state.error_message = message
        return JSONResponse(
            status_code=422,
            content=error_envelope(
                message,
                error_type="invalid_request_error",
                code="invalid_request",
                param=location or None,
            ),
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_exception_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        detail = exc.detail if isinstance(exc.detail, str) else "Request failed."
        code = http_error_code(exc.status_code)
        request.state.error_code = code
        request.state.error_type = "invalid_request_error"
        request.state.error_message = detail
        return JSONResponse(
            status_code=exc.status_code,
            content=error_envelope(
                detail,
                error_type="invalid_request_error",
                code=code,
                param=None,
            ),
            headers=exc.headers,
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request, exc: Exception
    ) -> JSONResponse:
        request.state.error_code = "internal_error"
        request.state.error_type = "server_error"
        request.state.error_message = "Internal server error."
        return internal_error_response()
