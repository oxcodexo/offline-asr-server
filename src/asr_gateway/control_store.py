"""Gateway-owned SQLite control plane store.

Holds the authoritative model catalog, API key metadata, and audit log. The
job store remains in ``jobs.sqlite3`` so existing deployments and tests keep
their independent database.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONTROL_DATABASE_NAME = "control.sqlite3"
SCHEMA_VERSION = 1

_MIGRATION_1 = (
    """
    CREATE TABLE metadata (
        key TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE models (
        id TEXT PRIMARY KEY,
        position INTEGER NOT NULL,
        definition_json TEXT NOT NULL,
        enabled INTEGER NOT NULL DEFAULT 0,
        in_toml INTEGER NOT NULL DEFAULT 1,
        source_enabled INTEGER NOT NULL DEFAULT 0,
        updated_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE api_keys (
        id TEXT PRIMARY KEY,
        label TEXT NOT NULL,
        key_hash TEXT NOT NULL,
        prefix TEXT NOT NULL,
        last4 TEXT NOT NULL,
        allowed_models_json TEXT,
        rate_limit_per_minute INTEGER NOT NULL DEFAULT 60,
        expires_at REAL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        created_by TEXT,
        source TEXT NOT NULL DEFAULT 'admin',
        revoked_at REAL,
        revoked_by TEXT,
        revocation_reason TEXT,
        previous_key_hash TEXT,
        previous_prefix TEXT,
        previous_last4 TEXT,
        previous_valid_until REAL,
        rotated_at REAL,
        last_used_at REAL,
        expiry_audited_at REAL
    )
    """,
    """
    CREATE INDEX idx_api_keys_label ON api_keys (label)
    """,
    """
    CREATE TABLE audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp REAL NOT NULL,
        actor_label TEXT,
        session_id TEXT,
        action TEXT NOT NULL,
        target TEXT,
        outcome TEXT NOT NULL,
        detail_json TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE INDEX idx_audit_timestamp ON audit_log (timestamp DESC)
    """,
)

MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = ((1, _MIGRATION_1),)


@dataclass
class StoredModel:
    id: str
    position: int
    definition: dict[str, Any]
    enabled: bool
    in_toml: bool
    source_enabled: bool
    updated_at: float


@dataclass
class ApiKeyRecord:
    id: str
    label: str
    key_hash: str
    prefix: str
    last4: str
    allowed_models: list[str] | None
    rate_limit_per_minute: int
    expires_at: float | None
    created_at: float
    updated_at: float
    created_by: str | None
    source: str
    revoked_at: float | None = None
    revoked_by: str | None = None
    revocation_reason: str | None = None
    previous_key_hash: str | None = None
    previous_prefix: str | None = None
    previous_last4: str | None = None
    previous_valid_until: float | None = None
    rotated_at: float | None = None
    last_used_at: float | None = None
    expiry_audited_at: float | None = None

    def is_revoked(self) -> bool:
        return self.revoked_at is not None

    def is_expired(self, now: float) -> bool:
        return self.expires_at is not None and self.expires_at <= now

    def rotation_active(self, now: float) -> bool:
        return (
            self.previous_key_hash is not None
            and self.previous_valid_until is not None
            and self.previous_valid_until > now
        )

    def status(self, now: float) -> str:
        if self.revoked_at is not None:
            return "revoked"
        if self.is_expired(now):
            return "expired"
        if self.rotation_active(now):
            return "rotation_grace"
        return "active"

    def public_dict(self, now: float) -> dict[str, Any]:
        return {
            "id": self.id,
            "object": "api_key",
            "label": self.label,
            "prefix": self.prefix,
            "last4": self.last4,
            "allowed_models": (
                None if self.allowed_models is None else list(self.allowed_models)
            ),
            "rate_limit_per_minute": self.rate_limit_per_minute,
            "expires_at": self.expires_at,
            "status": self.status(now),
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "created_by": self.created_by,
            "source": self.source,
            "revoked_at": self.revoked_at,
            "revoked_by": self.revoked_by,
            "revocation_reason": self.revocation_reason,
            "rotation": (
                {
                    "grace_until": self.previous_valid_until,
                    "active": self.rotation_active(now),
                    "rotated_at": self.rotated_at,
                    "previous_last4": self.previous_last4,
                }
                if self.rotated_at is not None
                else None
            ),
            "last_used_at": self.last_used_at,
        }


@dataclass
class AuditRecord:
    id: int
    timestamp: float
    actor_label: str | None
    session_id: str | None
    action: str
    target: str | None
    outcome: str
    detail: dict[str, Any] = field(default_factory=dict)

    def public_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "timestamp": self.timestamp,
            "actor_label": self.actor_label,
            "session_id": self.session_id,
            "action": self.action,
            "target": self.target,
            "outcome": self.outcome,
            "detail": self.detail,
        }


class ControlStore:
    """Thread-safe SQLite-backed control-plane store with migrations."""

    def __init__(self, path: Path, *, clock: Callable[[], float] = time.time) -> None:
        self._path = path
        self._clock = clock
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._opened = False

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
            self._migrate(connection)
        except Exception:
            connection.close()
            raise
        self._connection = connection
        self._opened = True
        return connection

    def _migrate(self, connection: sqlite3.Connection) -> None:
        current = int(connection.execute("PRAGMA user_version").fetchone()[0])
        for version, statements in MIGRATIONS:
            if version <= current:
                continue
            connection.execute("BEGIN IMMEDIATE")
            try:
                for statement in statements:
                    connection.execute(statement)
                connection.execute(f"PRAGMA user_version = {version}")
                connection.execute("COMMIT")
            except Exception:
                connection.execute("ROLLBACK")
                raise

    def schema_version(self) -> int:
        with self._lock:
            connection = self._ensure_connection()
            return int(connection.execute("PRAGMA user_version").fetchone()[0])

    def health(self) -> bool:
        with self._lock:
            try:
                if self._connection is not None:
                    if not self._path.is_file():
                        with suppress(sqlite3.Error):
                            self._connection.close()
                        self._connection = None
                        return False
                    self._connection.execute("PRAGMA user_version").fetchone()
                    return True
                if not self._path.exists():
                    if self._opened:
                        return False
                    parent = self._path.parent
                    return parent.is_dir() and os.access(
                        parent, os.R_OK | os.W_OK | os.X_OK
                    )
                if self._path.is_dir():
                    return False
                connection = self._ensure_connection()
                connection.execute("PRAGMA user_version").fetchone()
                return True
            except (sqlite3.Error, OSError):
                if self._connection is not None:
                    with suppress(sqlite3.Error):
                        self._connection.close()
                    self._connection = None
                return False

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

    # -- metadata ---------------------------------------------------------

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        rows = self._read("SELECT value FROM metadata WHERE key = ?", (key,))
        return str(rows[0]["value"]) if rows else default

    def set_meta(self, key: str, value: str) -> None:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO metadata (key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    def catalog_generation(self) -> int:
        raw = self.get_meta("catalog_generation", "0")
        try:
            return int(raw or "0")
        except ValueError:
            return 0

    def bump_catalog_generation(self) -> int:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT value FROM metadata WHERE key = 'catalog_generation'"
            ).fetchone()
            current = int(row["value"]) if row is not None else 0
            generation = current + 1
            connection.execute(
                "INSERT INTO metadata (key, value) VALUES ('catalog_generation', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (str(generation),),
            )
            return generation

    # -- models -----------------------------------------------------------

    def model_count(self) -> int:
        rows = self._read("SELECT COUNT(*) AS count FROM models")
        return int(rows[0]["count"])

    def seed_models(
        self, definitions: list[dict[str, Any]], *, now: float | None = None
    ) -> bool:
        """Seed the model catalog when empty. Returns True when seeding ran."""

        timestamp = self._clock() if now is None else now
        with self._transaction() as connection:
            count = int(connection.execute("SELECT COUNT(*) FROM models").fetchone()[0])
            if count > 0:
                return False
            for position, definition in enumerate(definitions):
                model_id = str(definition["id"])
                enabled = bool(definition.get("enabled", False))
                payload = {
                    key: value
                    for key, value in definition.items()
                    if key != "enabled"
                }
                connection.execute(
                    "INSERT INTO models (id, position, definition_json, enabled, "
                    "in_toml, source_enabled, updated_at) VALUES (?, ?, ?, ?, 1, ?, ?)",
                    (
                        model_id,
                        position,
                        json.dumps(payload, separators=(",", ":"), sort_keys=True),
                        1 if enabled else 0,
                        1 if enabled else 0,
                        timestamp,
                    ),
                )
            return True

    def list_models(self) -> list[StoredModel]:
        rows = self._read("SELECT * FROM models ORDER BY position ASC, id ASC")
        result: list[StoredModel] = []
        for row in rows:
            result.append(
                StoredModel(
                    id=str(row["id"]),
                    position=int(row["position"]),
                    definition=json.loads(str(row["definition_json"])),
                    enabled=bool(row["enabled"]),
                    in_toml=bool(row["in_toml"]),
                    source_enabled=bool(row["source_enabled"]),
                    updated_at=float(row["updated_at"]),
                )
            )
        return result

    def get_model(self, model_id: str) -> StoredModel | None:
        rows = self._read("SELECT * FROM models WHERE id = ?", (model_id,))
        if not rows:
            return None
        row = rows[0]
        return StoredModel(
            id=str(row["id"]),
            position=int(row["position"]),
            definition=json.loads(str(row["definition_json"])),
            enabled=bool(row["enabled"]),
            in_toml=bool(row["in_toml"]),
            source_enabled=bool(row["source_enabled"]),
            updated_at=float(row["updated_at"]),
        )

    def set_model_enabled(
        self,
        model_id: str,
        enabled: bool,
        *,
        now: float | None = None,
        in_toml: bool | None = None,
    ) -> None:
        timestamp = self._clock() if now is None else now
        with self._transaction() as connection:
            if in_toml is None:
                connection.execute(
                    "UPDATE models SET enabled = ?, updated_at = ? WHERE id = ?",
                    (1 if enabled else 0, timestamp, model_id),
                )
            else:
                connection.execute(
                    "UPDATE models SET enabled = ?, in_toml = ?, updated_at = ? "
                    "WHERE id = ?",
                    (1 if enabled else 0, 1 if in_toml else 0, timestamp, model_id),
                )

    def replace_models(
        self,
        models: list[StoredModel],
        *,
        allow_gpu_oversubscription: bool,
        now: float | None = None,
    ) -> None:
        timestamp = self._clock() if now is None else now
        with self._transaction() as connection:
            model_ids = [model.id for model in models]
            if model_ids:
                placeholders = ", ".join("?" for _ in model_ids)
                connection.execute(
                    f"DELETE FROM models WHERE id NOT IN ({placeholders})",
                    tuple(model_ids),
                )
            else:
                connection.execute("DELETE FROM models")
            for position, model in enumerate(models):
                payload = {
                    key: value
                    for key, value in model.definition.items()
                    if key != "enabled"
                }
                connection.execute(
                    "INSERT INTO models (id, position, definition_json, enabled, "
                    "in_toml, source_enabled, updated_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(id) DO UPDATE SET position = excluded.position, "
                    "definition_json = excluded.definition_json, "
                    "enabled = excluded.enabled, in_toml = excluded.in_toml, "
                    "source_enabled = excluded.source_enabled, "
                    "updated_at = excluded.updated_at",
                    (
                        model.id,
                        position,
                        json.dumps(payload, separators=(",", ":"), sort_keys=True),
                        1 if model.enabled else 0,
                        1 if model.in_toml else 0,
                        1 if model.source_enabled else 0,
                        timestamp,
                    ),
                )
            connection.execute(
                "INSERT INTO metadata (key, value) VALUES "
                "('allow_gpu_oversubscription', ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                ("true" if allow_gpu_oversubscription else "false",),
            )

    def allow_gpu_oversubscription(self) -> bool:
        return (self.get_meta("allow_gpu_oversubscription", "false") or "false") == "true"

    # -- API keys ---------------------------------------------------------

    def _row_to_key(self, row: sqlite3.Row) -> ApiKeyRecord:
        raw_allowed = row["allowed_models_json"]
        allowed = None if raw_allowed is None else json.loads(str(raw_allowed))
        return ApiKeyRecord(
            id=str(row["id"]),
            label=str(row["label"]),
            key_hash=str(row["key_hash"]),
            prefix=str(row["prefix"]),
            last4=str(row["last4"]),
            allowed_models=allowed,
            rate_limit_per_minute=int(row["rate_limit_per_minute"]),
            expires_at=(
                float(row["expires_at"]) if row["expires_at"] is not None else None
            ),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            created_by=row["created_by"],
            source=str(row["source"]),
            revoked_at=(
                float(row["revoked_at"]) if row["revoked_at"] is not None else None
            ),
            revoked_by=row["revoked_by"],
            revocation_reason=row["revocation_reason"],
            previous_key_hash=row["previous_key_hash"],
            previous_prefix=row["previous_prefix"],
            previous_last4=row["previous_last4"],
            previous_valid_until=(
                float(row["previous_valid_until"])
                if row["previous_valid_until"] is not None
                else None
            ),
            rotated_at=(
                float(row["rotated_at"]) if row["rotated_at"] is not None else None
            ),
            last_used_at=(
                float(row["last_used_at"]) if row["last_used_at"] is not None else None
            ),
            expiry_audited_at=(
                float(row["expiry_audited_at"])
                if row["expiry_audited_at"] is not None
                else None
            ),
        )

    def key_count(self) -> int:
        rows = self._read("SELECT COUNT(*) AS count FROM api_keys")
        return int(rows[0]["count"])

    def insert_key(
        self,
        *,
        key_id: str,
        label: str,
        key_hash: str,
        prefix: str,
        last4: str,
        allowed_models: list[str] | None,
        rate_limit_per_minute: int,
        expires_at: float | None,
        created_at: float,
        created_by: str | None,
        source: str,
    ) -> ApiKeyRecord:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO api_keys (id, label, key_hash, prefix, last4, "
                "allowed_models_json, rate_limit_per_minute, expires_at, created_at, "
                "updated_at, created_by, source) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    key_id,
                    label,
                    key_hash,
                    prefix,
                    last4,
                    None
                    if allowed_models is None
                    else json.dumps(allowed_models, separators=(",", ":")),
                    rate_limit_per_minute,
                    expires_at,
                    created_at,
                    created_at,
                    created_by,
                    source,
                ),
            )
        record = self.get_key(key_id)
        if record is None:  # pragma: no cover - defensive
            raise RuntimeError("inserted API key could not be read back")
        return record

    def get_key(self, key_id: str) -> ApiKeyRecord | None:
        rows = self._read("SELECT * FROM api_keys WHERE id = ?", (key_id,))
        return self._row_to_key(rows[0]) if rows else None

    def list_keys(self) -> list[ApiKeyRecord]:
        rows = self._read("SELECT * FROM api_keys ORDER BY created_at DESC, id ASC")
        return [self._row_to_key(row) for row in rows]

    def update_key(self, key_id: str, **fields: Any) -> ApiKeyRecord | None:
        allowed = {
            "label",
            "allowed_models_json",
            "rate_limit_per_minute",
            "expires_at",
            "updated_at",
            "key_hash",
            "prefix",
            "last4",
            "revoked_at",
            "revoked_by",
            "revocation_reason",
            "previous_key_hash",
            "previous_prefix",
            "previous_last4",
            "previous_valid_until",
            "rotated_at",
            "last_used_at",
            "expiry_audited_at",
        }
        invalid = set(fields) - allowed
        if invalid:
            raise ValueError(f"unsupported api key fields: {sorted(invalid)}")
        if not fields:
            return self.get_key(key_id)
        assignments = ", ".join(f"{name} = ?" for name in fields)
        values = list(fields.values())
        with self._transaction() as connection:
            cursor = connection.execute(
                f"UPDATE api_keys SET {assignments} WHERE id = ?",
                (*values, key_id),
            )
            if cursor.rowcount == 0:
                return None
        return self.get_key(key_id)

    # -- audit ------------------------------------------------------------

    def add_audit(
        self,
        *,
        actor_label: str | None,
        session_id: str | None,
        action: str,
        target: str | None,
        outcome: str,
        detail: dict[str, Any] | None = None,
        retention_days: int,
        max_rows: int,
        now: float | None = None,
    ) -> None:
        timestamp = self._clock() if now is None else now
        safe_detail = _sanitize_detail(detail or {})
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO audit_log (timestamp, actor_label, session_id, action, "
                "target, outcome, detail_json) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    timestamp,
                    actor_label,
                    session_id,
                    action,
                    target,
                    outcome,
                    json.dumps(safe_detail, separators=(",", ":"), sort_keys=True),
                ),
            )
            cutoff = timestamp - retention_days * 86400.0
            connection.execute(
                "DELETE FROM audit_log WHERE timestamp < ?", (cutoff,)
            )
            connection.execute(
                "DELETE FROM audit_log WHERE id NOT IN "
                "(SELECT id FROM audit_log ORDER BY id DESC LIMIT ?)",
                (max_rows,),
            )

    def list_audit(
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
        clauses: list[str] = []
        parameters: list[Any] = []
        if action:
            clauses.append("action LIKE ?")
            parameters.append(f"{action}%")
        if actor_label:
            clauses.append("actor_label = ?")
            parameters.append(actor_label)
        if target:
            clauses.append("target = ?")
            parameters.append(target)
        if outcome:
            clauses.append("outcome = ?")
            parameters.append(outcome)
        if since is not None:
            clauses.append("timestamp >= ?")
            parameters.append(since)
        if until is not None:
            clauses.append("timestamp <= ?")
            parameters.append(until)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        total_rows = self._read(
            f"SELECT COUNT(*) AS count FROM audit_log {where}", tuple(parameters)
        )
        total = int(total_rows[0]["count"])
        rows = self._read(
            f"SELECT * FROM audit_log {where}"
            "ORDER BY timestamp DESC, id DESC LIMIT ? OFFSET ?",
            (*parameters, limit, offset),
        )
        entries = [
            AuditRecord(
                id=int(row["id"]),
                timestamp=float(row["timestamp"]),
                actor_label=row["actor_label"],
                session_id=row["session_id"],
                action=str(row["action"]),
                target=row["target"],
                outcome=str(row["outcome"]),
                detail=json.loads(str(row["detail_json"])),
            )
            for row in rows
        ]
        return entries, total

    def prune_audit(
        self,
        *,
        retention_days: int,
        max_rows: int,
        now: float | None = None,
    ) -> None:
        timestamp = self._clock() if now is None else now
        cutoff = timestamp - retention_days * 86400.0
        with self._transaction() as connection:
            connection.execute("DELETE FROM audit_log WHERE timestamp < ?", (cutoff,))
            connection.execute(
                "DELETE FROM audit_log WHERE id NOT IN "
                "(SELECT id FROM audit_log ORDER BY id DESC LIMIT ?)",
                (max_rows,),
            )


_SECRET_DETAIL_KEYS = frozenset(
    {"key", "secret", "token", "password", "toml", "admin_key", "api_key"}
)


def _sanitize_detail(detail: dict[str, Any]) -> dict[str, Any]:
    sanitized: dict[str, Any] = {}
    for key, value in detail.items():
        lowered = key.lower()
        if lowered in _SECRET_DETAIL_KEYS or any(
            lowered.endswith(f"_{token}") for token in _SECRET_DETAIL_KEYS
        ):
            sanitized[key] = "[redacted]"
        elif isinstance(value, dict):
            sanitized[key] = _sanitize_detail(value)
        elif isinstance(value, list):
            sanitized[key] = [
                _sanitize_detail(item) if isinstance(item, dict) else item
                for item in value
            ]
        else:
            sanitized[key] = value
    return sanitized


__all__ = [
    "ApiKeyRecord",
    "AuditRecord",
    "CONTROL_DATABASE_NAME",
    "ControlStore",
    "SCHEMA_VERSION",
    "StoredModel",
]
