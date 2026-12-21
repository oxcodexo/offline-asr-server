"""Per-API-key sliding-window rate limiting."""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable


class RateLimiter:
    """Track request timestamps per key label and enforce requests/minute."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._events: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, identity: str, limit_per_minute: int) -> int | None:
        """Record a request or return Retry-After seconds when over limit."""

        now = self._clock()
        window_start = now - 60.0
        with self._lock:
            events = self._events.setdefault(identity, deque())
            while events and events[0] <= window_start:
                events.popleft()
            if len(events) >= limit_per_minute:
                retry_after = events[0] + 60.0 - now
                return max(1, math.ceil(retry_after))
            events.append(now)
        return None
