"""Small HTTP helpers shared by the gateway and workers."""

from __future__ import annotations

import re
import uuid

MAX_REQUEST_ID_LENGTH = 128
CAPABILITY_PROBE_HEADER = "X-ASR-Capability-Probe"
CAPABILITY_PROBE_VALUE = "1"
REQUEST_ID_PATTERN = re.compile(rf"^[A-Za-z0-9._:-]{{1,{MAX_REQUEST_ID_LENGTH}}}$")


def validate_request_id(value: object) -> str | None:
    """Return a valid request ID value, or None when it is unusable."""

    if isinstance(value, str) and REQUEST_ID_PATTERN.fullmatch(value):
        return value
    return None


def resolve_request_id(value: object) -> str:
    """Keep a valid incoming request ID or generate a fresh one."""

    return validate_request_id(value) or uuid.uuid4().hex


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
