"""Bearer API key authentication for public routes."""

from __future__ import annotations

from fastapi import Request

from asr_contracts.http import parse_bearer_token
from asr_gateway.config import ApiPrincipal
from asr_gateway.errors import ApiError
from asr_gateway.request_context import get_key_service, get_rate_limiter, get_settings


async def require_api_key(request: Request) -> ApiPrincipal:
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
    auth = get_key_service(request).authenticate(token)
    if auth is None:
        raise ApiError(
            401,
            "Incorrect API key provided.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if auth.expired:
        raise ApiError(
            401,
            "API key has expired.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    principal = auth.principal
    request.state.api_key_label = principal.label
    request.state.api_key_id = principal.key_id
    retry_after = get_rate_limiter(request).check(
        principal.key_id or principal.label, principal.rate_limit_per_minute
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


async def require_admin_key(request: Request) -> ApiPrincipal:
    """Authenticate an admin request with explicit gating semantics.

    When no admin key is configured the admin namespace behaves as if it does
    not exist (404). A valid regular API key is forbidden (403), while missing
    or invalid credentials are unauthorized (401).
    """

    settings = get_settings(request)
    if not settings.admin_configured:
        raise ApiError(
            404,
            "The admin API is not enabled.",
            code="not_found",
        )
    authorization = request.headers.get("authorization")
    token = parse_bearer_token(authorization)
    if token is None:
        raise ApiError(
            401,
            "Missing or invalid admin bearer key.",
            code="invalid_admin_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    principal = settings.authenticate_admin(token)
    if principal is not None:
        request.state.api_key_label = principal.label
        request.state.admin_authenticated = True
        request.state.admin_actor = principal.label
        return principal
    managed_auth = get_key_service(request).authenticate(token)
    if (
        (managed_auth is not None and not managed_auth.expired)
        or settings.authenticate(token) is not None
    ):
        raise ApiError(
            403,
            "A regular API key cannot access the admin API.",
            code="admin_required",
        )
    raise ApiError(
        401,
        "Incorrect admin key provided.",
        code="invalid_admin_key",
        headers={"WWW-Authenticate": "Bearer"},
    )
