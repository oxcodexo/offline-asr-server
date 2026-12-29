"""In-memory admin UI sessions, CSRF tokens, and login throttling."""

from __future__ import annotations

import hmac
import ipaddress
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from asr_gateway.config import AdminSettings

SESSION_COOKIE_NAME = "asr_admin_session"


@dataclass
class AdminSession:
    session_id: str
    label: str
    csrf_token: str
    created_at: float
    last_seen_at: float
    flashes: list[dict[str, str]] = field(default_factory=list)

    def add_flash(self, message: str, *, level: str = "info") -> None:
        self.flashes.append({"message": message, "level": level})

    def pop_flashes(self) -> list[dict[str, str]]:
        items = list(self.flashes)
        self.flashes.clear()
        return items


class AdminSessionManager:
    """Tracks admin UI sessions in process memory.

    Sessions are intentionally short-lived and are invalidated on restart.
    """

    def __init__(
        self,
        *,
        idle_timeout_seconds: float,
        absolute_timeout_seconds: float,
        login_max_failures: int,
        login_window_seconds: float,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._idle_timeout = idle_timeout_seconds
        self._absolute_timeout = absolute_timeout_seconds
        self._login_max_failures = login_max_failures
        self._login_window = login_window_seconds
        self._clock = clock
        self._sessions: dict[str, AdminSession] = {}
        self._failures: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    @property
    def idle_timeout_seconds(self) -> float:
        return self._idle_timeout

    @property
    def absolute_timeout_seconds(self) -> float:
        return self._absolute_timeout

    def create_session(self, label: str) -> AdminSession:
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            session = AdminSession(
                session_id=secrets.token_urlsafe(32),
                label=label,
                csrf_token=secrets.token_urlsafe(32),
                created_at=now,
                last_seen_at=now,
            )
            self._sessions[session.session_id] = session
            return session

    def get_session(self, session_id: str | None) -> AdminSession | None:
        if not session_id:
            return None
        now = self._clock()
        with self._lock:
            self._prune_locked(now)
            session = self._sessions.get(session_id)
            if session is None:
                return None
            session.last_seen_at = now
            return session

    def delete_session(self, session_id: str) -> AdminSession | None:
        with self._lock:
            return self._sessions.pop(session_id, None)

    def logout_all(self) -> int:
        with self._lock:
            count = len(self._sessions)
            self._sessions.clear()
            return count

    def login_retry_after(self, client_ip: str) -> int | None:
        now = self._clock()
        with self._lock:
            attempts = self._recent_failures_locked(client_ip, now)
            if len(attempts) < self._login_max_failures:
                return None
            oldest = attempts[0]
            return max(1, int(oldest + self._login_window - now + 0.999))

    def record_login_failure(self, client_ip: str) -> None:
        now = self._clock()
        with self._lock:
            attempts = self._recent_failures_locked(client_ip, now)
            attempts.append(now)
            self._failures[client_ip] = attempts

    def record_login_success(self, client_ip: str) -> None:
        with self._lock:
            self._failures.pop(client_ip, None)

    def _recent_failures_locked(
        self, client_ip: str, now: float
    ) -> deque[float]:
        attempts = self._failures.get(client_ip)
        if attempts is None:
            attempts = deque()
            self._failures[client_ip] = attempts
        cutoff = now - self._login_window
        while attempts and attempts[0] <= cutoff:
            attempts.popleft()
        return attempts

    def _prune_locked(self, now: float) -> None:
        expired = []
        for session_id, session in self._sessions.items():
            if (
                now - session.last_seen_at > self._idle_timeout
                or now - session.created_at > self._absolute_timeout
            ):
                expired.append(session_id)
        for session_id in expired:
            self._sessions.pop(session_id, None)


def verify_csrf(session: AdminSession, provided: str | None) -> bool:
    if not provided:
        return False
    return hmac.compare_digest(session.csrf_token, provided)


def _parse_networks(entries: list[str]) -> list[ipaddress.IPv4Network | ipaddress.IPv6Network]:
    networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network] = []
    for raw in entries:
        value = raw.strip()
        if not value:
            continue
        try:
            networks.append(ipaddress.ip_network(value, strict=False))
        except ValueError:
            continue
    return networks


def _is_trusted(
    address: str, networks: list[ipaddress.IPv4Network | ipaddress.IPv6Network]
) -> bool:
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return any(ip in network for network in networks)


def resolve_client_ip(request: Request, settings: AdminSettings) -> str:
    """Resolve the client IP, honoring X-Forwarded-For only from trusted proxies."""

    peer = request.client.host if request.client is not None else "unknown"
    networks = _parse_networks(settings.trusted_proxies)
    if not networks or not _is_trusted(peer, networks):
        return peer
    forwarded = request.headers.get("x-forwarded-for")
    if not forwarded:
        return peer
    hops = [item.strip() for item in forwarded.split(",") if item.strip()]
    for hop in reversed(hops):
        if _is_trusted(hop, networks):
            continue
        return hop
    return hops[0] if hops else peer


def admin_metadata(settings: AdminSettings) -> dict[str, Any]:
    return settings.model_dump()


__all__ = [
    "AdminSession",
    "AdminSessionManager",
    "SESSION_COOKIE_NAME",
    "resolve_client_ip",
    "verify_csrf",
]
