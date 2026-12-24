"""Shared JSON logging setup for gateway, supervisor, and workers."""

from __future__ import annotations

import json
import logging
import re
import sys
import threading
from datetime import UTC, datetime
from typing import Any

EXTRA_FIELDS = (
    "event",
    "component",
    "worker_id",
    "model_id",
    "job_id",
    "request_id",
    "method",
    "path",
    "host",
    "port",
    "status_code",
    "duration_ms",
    "audio_duration_ms",
    "chunk_index",
    "chunk_count",
    "attempt",
    "api_key_label",
    "adapter",
    "gpu_id",
    "gpu_ids",
    "container_id",
    "address",
    "reason",
    "service",
    "version",
    "reaped_count",
    "model_ids",
    "active_leases",
    "error_code",
    "error_type",
    "error",
    "child",
    "exit_code",
    "signal",
    "pid",
)

_COMPONENT_PREFIXES = (
    ("asr_gateway", "gateway"),
    ("asr_supervisor", "supervisor"),
    ("asr_worker_qwen_hf", "worker-qwen-hf"),
    ("asr_worker_vllm", "worker-vllm"),
    ("asr_worker_transformers5", "worker-transformers5"),
    ("asr_fake_worker", "worker-fake"),
)
_REDACTED = "[REDACTED]"
_BEARER_PATTERN = re.compile(r"(?i)\b(bearer\s+)[A-Za-z0-9._~+/=-]+")
_REGISTERED_SECRETS: set[str] = set()
_SECRETS_LOCK = threading.Lock()


def register_secret(value: str | None) -> None:
    """Register a secret value so it is scrubbed from all JSON log output."""

    if not value:
        return
    with _SECRETS_LOCK:
        _REGISTERED_SECRETS.add(value)


def _redact_text(text: str) -> str:
    with _SECRETS_LOCK:
        secrets = sorted(_REGISTERED_SECRETS, key=len, reverse=True)
    redacted = text
    for secret in secrets:
        if secret in redacted:
            redacted = redacted.replace(secret, _REDACTED)
    return _BEARER_PATTERN.sub(rf"\1{_REDACTED}", redacted)


def redact_text(text: str) -> str:
    """Scrub registered secrets and bearer tokens from a text value."""

    return _redact_text(text)


def _redact_value(value: Any) -> Any:
    if isinstance(value, str):
        return _redact_text(value)
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _redact_value(item) for key, item in value.items()}
    return value


def _component_for(logger_name: str) -> str:
    for prefix, component in _COMPONENT_PREFIXES:
        if logger_name == prefix or logger_name.startswith(f"{prefix}."):
            return component
    return "asr"


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname.lower(),
            "logger": record.name,
            "message": record.getMessage(),
        }
        for field in EXTRA_FIELDS:
            value = getattr(record, field, None)
            if value is not None:
                payload[field] = value
        if "component" not in payload:
            payload["component"] = _component_for(record.name)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(
            _redact_value(payload), separators=(",", ":"), default=str
        )


def configure_logging(level: int = logging.INFO) -> None:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logger = logging.getLogger(name)
        logger.handlers.clear()
        logger.propagate = True


__all__ = [
    "EXTRA_FIELDS",
    "JsonFormatter",
    "configure_logging",
    "redact_text",
    "register_secret",
]
