"""Bounded audit log service for admin actions."""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

from asr_gateway.control_store import AuditRecord, ControlStore


class AuditService:
    def __init__(
        self,
        store: ControlStore,
        *,
        retention_days: int,
        max_rows: int,
        clock: Callable[[], float],
    ) -> None:
        self._store = store
        self._retention_days = retention_days
        self._max_rows = max_rows
        self._clock = clock

    def record(
        self,
        *,
        actor_label: str | None,
        session_id: str | None = None,
        action: str,
        target: str | None = None,
        outcome: str = "success",
        detail: dict[str, Any] | None = None,
    ) -> None:
        self._store.add_audit(
            actor_label=actor_label,
            session_id=session_id,
            action=action,
            target=target,
            outcome=outcome,
            detail=detail,
            retention_days=self._retention_days,
            max_rows=self._max_rows,
            now=self._clock(),
        )

    def list(
        self,
        *,
        action: str | None = None,
        actor_label: str | None = None,
        target: str | None = None,
        outcome: str | None = None,
        since: float | None = None,
        until: float | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[AuditRecord], int]:
        return self._store.list_audit(
            action=action,
            actor_label=actor_label,
            target=target,
            outcome=outcome,
            since=since,
            until=until,
            limit=limit,
            offset=offset,
        )

    def prune(self) -> None:
        self._store.prune_audit(
            retention_days=self._retention_days,
            max_rows=self._max_rows,
            now=self._clock(),
        )

    def legacy_notice(self) -> dict[str, Any] | None:
        raw = self._store.get_meta("legacy_import_notice")
        if not raw:
            return None
        try:
            notice = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(notice, dict) or notice.get("acknowledged"):
            return None
        return notice

    def acknowledge_legacy_notice(self) -> None:
        raw = self._store.get_meta("legacy_import_notice")
        if not raw:
            return
        try:
            notice = json.loads(raw)
        except ValueError:
            return
        if isinstance(notice, dict):
            notice["acknowledged"] = True
            self._store.set_meta(
                "legacy_import_notice", json.dumps(notice, separators=(",", ":"))
            )


__all__ = ["AuditService"]
