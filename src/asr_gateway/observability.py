"""Bounded in-memory operational error summaries."""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

from asr_logging import redact_text

DEFAULT_RECENT_ERROR_LIMIT = 100
MAX_ERROR_MESSAGE_LENGTH = 1024


class RecentErrorStore:
    """Fixed-size newest-first error ring without request payloads or secrets."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_RECENT_ERROR_LIMIT,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self._entries: deque[dict[str, Any]] = deque(maxlen=max_entries)
        self._max_entries = max_entries
        self._clock = clock
        self._lock = threading.Lock()

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def add(
        self,
        *,
        code: str,
        message: str,
        model_id: str | None = None,
        job_id: str | None = None,
        request_id: str | None = None,
    ) -> None:
        sanitized = redact_text(" ".join(str(message).splitlines()).strip())
        if len(sanitized) > MAX_ERROR_MESSAGE_LENGTH:
            sanitized = sanitized[:MAX_ERROR_MESSAGE_LENGTH] + "..."
        timestamp = datetime.fromtimestamp(self._clock(), UTC).isoformat()
        entry: dict[str, Any] = {
            "code": code,
            "message": sanitized,
            "model": model_id,
            "model_id": model_id,
            "job_id": job_id,
            "request_id": request_id,
            "timestamp": timestamp,
        }
        with self._lock:
            self._entries.append(entry)

    def snapshot(self, *, limit: int | None = None) -> list[dict[str, Any]]:
        with self._lock:
            entries = list(reversed(self._entries))
        if limit is not None:
            entries = entries[:limit]
        return [dict(entry) for entry in entries]

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


__all__ = ["DEFAULT_RECENT_ERROR_LIMIT", "RecentErrorStore"]
