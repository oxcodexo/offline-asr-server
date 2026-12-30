"""Bounded SQLite metadata store for synchronous transcription requests.

Sync request metadata lives in the gateway control database so deployments keep
one authoritative control-plane file. The store deliberately records only
status/correlation metadata: never transcript bodies or audio paths.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})


class RequestStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class RequestRecord:
    request_id: str
    owner: str
    owner_key_id: str | None
    model: str
    response_format: str
    status: RequestStatus
    cancel_requested: bool
    created_at: float
    updated_at: float
    started_at: float | None
    finished_at: float | None
    expires_at: float | None
    error_code: str | None
    error_message: str | None
    duration_seconds: float | None = None
    language: str | None = None

    @property
    def work_may_continue(self) -> bool:
        return self.status is RequestStatus.RUNNING and self.cancel_requested


_REQUEST_COLUMNS = (
    "request_id, owner, owner_key_id, model, response_format, status, "
    "cancel_requested, created_at, updated_at, started_at, finished_at, "
    "expires_at, error_code, error_message, duration_seconds, language"
)


class RequestStore:
    """Thread-safe SQLite store for sync request tracking metadata."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None

    @property
    def path(self) -> Path:
        return self._path

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

    def _ensure_connection(self) -> sqlite3.Connection:
        if self._connection is not None:
            return self._connection
        self._path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(
            str(self._path),
            timeout=30.0,
            isolation_level=None,
            check_same_thread=False,
        )
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA busy_timeout = 30000")
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sync_requests (
                    request_id TEXT PRIMARY KEY,
                    owner TEXT NOT NULL,
                    owner_key_id TEXT,
                    model TEXT NOT NULL,
                    response_format TEXT NOT NULL,
                    status TEXT NOT NULL CHECK (
                        status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')
                    ),
                    cancel_requested INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    started_at REAL,
                    finished_at REAL,
                    expires_at REAL,
                    error_code TEXT,
                    error_message TEXT,
                    duration_seconds REAL,
                    language TEXT
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_sync_requests_owner_created "
                "ON sync_requests (owner, created_at DESC)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_sync_requests_status_created "
                "ON sync_requests (status, created_at ASC)"
            )
        except Exception:
            connection.close()
            raise
        self._connection = connection
        return connection

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            connection = self._ensure_connection()
            connection.execute("BEGIN IMMEDIATE")
            try:
                yield connection
            except Exception:
                connection.execute("ROLLBACK")
                raise
            else:
                connection.execute("COMMIT")

    def _read(self, sql: str, parameters: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            connection = self._ensure_connection()
            return list(connection.execute(sql, parameters).fetchall())

    def _row_to_record(self, row: sqlite3.Row) -> RequestRecord:
        return RequestRecord(
            request_id=str(row["request_id"]),
            owner=str(row["owner"]),
            owner_key_id=(str(row["owner_key_id"]) if row["owner_key_id"] is not None else None),
            model=str(row["model"]),
            response_format=str(row["response_format"]),
            status=RequestStatus(str(row["status"])),
            cancel_requested=bool(row["cancel_requested"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            started_at=(float(row["started_at"]) if row["started_at"] is not None else None),
            finished_at=(float(row["finished_at"]) if row["finished_at"] is not None else None),
            expires_at=(float(row["expires_at"]) if row["expires_at"] is not None else None),
            error_code=row["error_code"],
            error_message=row["error_message"],
            duration_seconds=(
                float(row["duration_seconds"]) if row["duration_seconds"] is not None else None
            ),
            language=row["language"],
        )

    def create_request(
        self,
        *,
        request_id: str,
        owner: str,
        owner_key_id: str | None,
        model: str,
        response_format: str,
        created_at: float,
    ) -> RequestRecord:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO sync_requests (request_id, owner, owner_key_id, model, "
                "response_format, status, cancel_requested, created_at, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?) "
                "ON CONFLICT(request_id) DO UPDATE SET "
                "owner = excluded.owner, owner_key_id = excluded.owner_key_id, "
                "model = excluded.model, response_format = excluded.response_format, "
                "status = excluded.status, cancel_requested = 0, "
                "created_at = excluded.created_at, updated_at = excluded.updated_at, "
                "started_at = NULL, finished_at = NULL, expires_at = NULL, "
                "error_code = NULL, error_message = NULL, duration_seconds = NULL, "
                "language = NULL",
                (
                    request_id,
                    owner,
                    owner_key_id,
                    model,
                    response_format,
                    RequestStatus.QUEUED.value,
                    created_at,
                    created_at,
                ),
            )
        record = self.get_request(request_id)
        if record is None:  # pragma: no cover - defensive
            raise RuntimeError("inserted sync request could not be read back")
        return record

    def get_request(self, request_id: str) -> RequestRecord | None:
        rows = self._read(
            f"SELECT {_REQUEST_COLUMNS} FROM sync_requests WHERE request_id = ?",
            (request_id,),
        )
        return self._row_to_record(rows[0]) if rows else None

    def get_request_for_key(
        self,
        request_id: str,
        *,
        owner_key_id: str | None,
        owner_label: str | None = None,
    ) -> RequestRecord | None:
        if owner_key_id is not None:
            if owner_label is None:
                rows = self._read(
                    f"SELECT {_REQUEST_COLUMNS} FROM sync_requests "
                    "WHERE request_id = ? AND owner_key_id = ?",
                    (request_id, owner_key_id),
                )
            else:
                rows = self._read(
                    f"SELECT {_REQUEST_COLUMNS} FROM sync_requests "
                    "WHERE request_id = ? AND (owner_key_id = ? OR "
                    "(owner_key_id IS NULL AND owner = ?))",
                    (request_id, owner_key_id, owner_label),
                )
        else:
            rows = self._read(
                f"SELECT {_REQUEST_COLUMNS} FROM sync_requests WHERE request_id = ? AND owner = ?",
                (request_id, owner_label or ""),
            )
        return self._row_to_record(rows[0]) if rows else None

    def list_requests(
        self,
        *,
        owner: str | None = None,
        owner_key_id: str | None = None,
        owner_label: str | None = None,
        status: RequestStatus | None = None,
        model: str | None = None,
        request_id: str | None = None,
        search: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[RequestRecord], int]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if owner is not None:
            clauses.append("owner = ?")
            parameters.append(owner)
        if owner_key_id is not None:
            if owner_label is not None:
                clauses.append("(owner_key_id = ? OR (owner_key_id IS NULL AND owner = ?))")
                parameters.extend([owner_key_id, owner_label])
            else:
                clauses.append("owner_key_id = ?")
                parameters.append(owner_key_id)
        if status is not None:
            clauses.append("status = ?")
            parameters.append(status.value)
        if model is not None:
            clauses.append("model = ?")
            parameters.append(model)
        if request_id is not None:
            clauses.append("request_id = ?")
            parameters.append(request_id)
        if search:
            like = f"%{search}%"
            clauses.append(
                "(request_id LIKE ? OR owner LIKE ? OR model LIKE ? OR response_format LIKE ?)"
            )
            parameters.extend([like, like, like, like])
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        count_rows = self._read(
            f"SELECT COUNT(*) AS count FROM sync_requests {where}",
            tuple(parameters),
        )
        total = int(count_rows[0]["count"])
        rows = self._read(
            f"SELECT {_REQUEST_COLUMNS} FROM sync_requests {where}"
            "ORDER BY created_at DESC, rowid DESC LIMIT ? OFFSET ?",
            (*parameters, limit, offset),
        )
        return [self._row_to_record(row) for row in rows], total

    def count_by_status(
        self,
        *,
        owner: str | None = None,
        model: str | None = None,
    ) -> dict[str, int]:
        counts = {item.value: 0 for item in RequestStatus}
        clauses: list[str] = []
        parameters: list[Any] = []
        if owner is not None:
            clauses.append("owner = ?")
            parameters.append(owner)
        if model is not None:
            clauses.append("model = ?")
            parameters.append(model)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        rows = self._read(
            f"SELECT status, COUNT(*) AS count FROM sync_requests {where}GROUP BY status",
            tuple(parameters),
        )
        for row in rows:
            status_name = str(row["status"])
            if status_name in counts:
                counts[status_name] = int(row["count"])
        return counts

    def mark_running(self, request_id: str, *, now: float) -> RequestRecord | None:
        with self._transaction() as connection:
            connection.execute(
                "UPDATE sync_requests SET status = ?, "
                "started_at = COALESCE(started_at, ?), updated_at = ? "
                "WHERE request_id = ? AND status = ?",
                (
                    RequestStatus.RUNNING.value,
                    now,
                    now,
                    request_id,
                    RequestStatus.QUEUED.value,
                ),
            )
        return self.get_request(request_id)

    def mark_cancel_requested(
        self, request_id: str, *, now: float
    ) -> tuple[RequestRecord | None, bool]:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status, cancel_requested FROM sync_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                return None, False
            current = RequestStatus(str(row["status"]))
            if current in {RequestStatus.SUCCEEDED, RequestStatus.FAILED}:
                return self.get_request(request_id), False
            if current is RequestStatus.CANCELLED:
                return self.get_request(request_id), False
            changed = not bool(row["cancel_requested"])
            connection.execute(
                "UPDATE sync_requests SET cancel_requested = 1, "
                "status = CASE WHEN status = ? THEN ? ELSE status END, "
                "started_at = CASE WHEN started_at IS NULL THEN ? ELSE started_at END, "
                "updated_at = ? WHERE request_id = ?",
                (
                    RequestStatus.QUEUED.value,
                    RequestStatus.RUNNING.value,
                    now,
                    now,
                    request_id,
                ),
            )
        return self.get_request(request_id), changed

    def complete_request(
        self,
        request_id: str,
        *,
        now: float,
        retention_seconds: float,
        duration_seconds: float | None = None,
        language: str | None = None,
    ) -> tuple[RequestRecord | None, bool]:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status, cancel_requested FROM sync_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                return None, False
            current = RequestStatus(str(row["status"]))
            if current in TERMINAL_STATUSES or bool(row["cancel_requested"]):
                return self.get_request(request_id), False
            connection.execute(
                "UPDATE sync_requests SET status = ?, finished_at = ?, "
                "expires_at = ?, updated_at = ?, error_code = NULL, "
                "error_message = NULL, duration_seconds = ?, language = ? "
                "WHERE request_id = ?",
                (
                    RequestStatus.SUCCEEDED.value,
                    now,
                    now + retention_seconds,
                    now,
                    duration_seconds,
                    language,
                    request_id,
                ),
            )
        return self.get_request(request_id), True

    def fail_request(
        self,
        request_id: str,
        *,
        now: float,
        retention_seconds: float,
        error_code: str | None,
        error_message: str | None,
    ) -> tuple[RequestRecord | None, bool]:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status, cancel_requested FROM sync_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                return None, False
            current = RequestStatus(str(row["status"]))
            if current in TERMINAL_STATUSES or bool(row["cancel_requested"]):
                return self.get_request(request_id), False
            connection.execute(
                "UPDATE sync_requests SET status = ?, finished_at = ?, "
                "expires_at = ?, updated_at = ?, error_code = ?, "
                "error_message = ? WHERE request_id = ?",
                (
                    RequestStatus.FAILED.value,
                    now,
                    now + retention_seconds,
                    now,
                    error_code,
                    error_message,
                    request_id,
                ),
            )
        return self.get_request(request_id), True

    def settle_cancelled(
        self,
        request_id: str,
        *,
        now: float,
        retention_seconds: float,
    ) -> tuple[RequestRecord | None, bool]:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status FROM sync_requests WHERE request_id = ?",
                (request_id,),
            ).fetchone()
            if row is None:
                return None, False
            current = RequestStatus(str(row["status"]))
            if current in TERMINAL_STATUSES:
                return self.get_request(request_id), False
            connection.execute(
                "UPDATE sync_requests SET status = ?, cancel_requested = 1, "
                "finished_at = ?, expires_at = ?, updated_at = ?, "
                "error_code = NULL, error_message = NULL WHERE request_id = ?",
                (
                    RequestStatus.CANCELLED.value,
                    now,
                    now + retention_seconds,
                    now,
                    request_id,
                ),
            )
        return self.get_request(request_id), True

    def delete_expired(self, now: float) -> list[str]:
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT request_id FROM sync_requests WHERE status IN (?, ?, ?) "
                "AND expires_at IS NOT NULL AND expires_at <= ?",
                (
                    RequestStatus.SUCCEEDED.value,
                    RequestStatus.FAILED.value,
                    RequestStatus.CANCELLED.value,
                    now,
                ),
            ).fetchall()
            request_ids = [str(row["request_id"]) for row in rows]
            if request_ids:
                placeholders = ", ".join("?" for _ in request_ids)
                connection.execute(
                    f"DELETE FROM sync_requests WHERE request_id IN ({placeholders})",
                    tuple(request_ids),
                )
            return request_ids

    def health(self) -> bool:
        with self._lock:
            try:
                connection = self._ensure_connection()
                connection.execute("SELECT 1").fetchone()
                return True
            except (sqlite3.Error, OSError):
                with suppress(sqlite3.Error):
                    if self._connection is not None:
                        self._connection.close()
                self._connection = None
                return False


def serialize_request(record: RequestRecord, *, admin: bool = False) -> dict[str, Any]:
    error = None
    if record.error_code is not None:
        error = {"code": record.error_code, "message": record.error_message or ""}
    payload: dict[str, Any] = {
        "id": record.request_id,
        "request_id": record.request_id,
        "object": "request",
        "status": record.status.value,
        "model": record.model,
        "response_format": record.response_format,
        "created_at": record.created_at,
        "updated_at": record.updated_at,
        "started_at": record.started_at,
        "finished_at": record.finished_at,
        "expires_at": record.expires_at,
        "duration_seconds": record.duration_seconds,
        "language": record.language,
        "cancel_requested": record.cancel_requested,
        "work_may_continue": record.work_may_continue,
        "cancellation": {
            "cancel_requested": record.cancel_requested,
            "work_may_continue": record.work_may_continue,
        },
        "error": error,
    }
    if admin:
        payload["owner"] = record.owner
        payload["owner_key_id"] = record.owner_key_id
    return payload


__all__ = [
    "RequestRecord",
    "RequestStatus",
    "RequestStore",
    "TERMINAL_STATUSES",
    "serialize_request",
]
