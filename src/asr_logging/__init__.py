"""Shared JSON logging setup for gateway, supervisor, and workers."""

from __future__ import annotations

import json
import logging
import sys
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
    "error_code",
    "error_type",
    "error",
)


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
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, separators=(",", ":"), default=str)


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


__all__ = ["EXTRA_FIELDS", "JsonFormatter", "configure_logging"]
