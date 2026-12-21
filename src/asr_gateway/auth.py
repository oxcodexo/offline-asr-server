"""Bearer API key authentication for public routes."""

from __future__ import annotations

from fastapi import Request

from asr_contracts.http import parse_bearer_token
from asr_gateway.config import ApiPrincipal
from asr_gateway.errors import ApiError
from asr_gateway.request_context import get_rate_limiter, get_settings


async def require_api_key(request: Request) -> ApiPrincipal:
    settings = get_settings(request)
    authorization = request.headers.get("authorization")
    if not authorization:
        raise ApiError(
            401,
            "Missing bearer API key. Provide an Authorization: Bearer <key> header.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    token = parse_bearer_token(authorization)
    if token is None:
        raise ApiError(
            401,
            "Invalid Authorization header. Use a bearer API key.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    principal = settings.authenticate(token)
    if principal is None:
        raise ApiError(
            401,
            "Incorrect API key provided.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.api_key_label = principal.label
    retry_after = get_rate_limiter(request).check(
        principal.label, principal.rate_limit_per_minute
    )
    if retry_after is not None:
        raise ApiError(
            429,
            "Rate limit exceeded for this API key. Retry after the limit window.",
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
            headers={"Retry-After": str(retry_after)},
        )
    return principal
