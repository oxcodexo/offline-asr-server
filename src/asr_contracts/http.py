"""Small HTTP helpers shared by the gateway and workers."""

from __future__ import annotations


def parse_bearer_token(header: str | None) -> str | None:
    """Return the token from an ``Authorization: Bearer <token>`` header."""

    if not header:
        return None
    scheme, _, value = header.partition(" ")
    if scheme.lower() != "bearer":
        return None
    token = value.strip()
    return token or None


def http_error_code(status_code: int) -> str:
    """Default error code for HTTP exceptions raised by the framework."""

    return "not_found" if status_code == 404 else "http_error"
