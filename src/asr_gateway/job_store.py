"""Durable SQLite job store for asynchronous transcription jobs."""

from __future__ import annotations

import json
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Literal

JOBS_DATABASE_NAME = "jobs.sqlite3"
SCHEMA_VERSION = 4
TERMINAL_STATUSES = frozenset({"succeeded", "failed", "cancelled"})

_JOB_COLUMNS = (
    "id, request_id, owner, owner_key_id, model, language, adapter_options, status, "
    "cancel_requested, created_at, updated_at, started_at, finished_at, expires_at, "
    "duration_seconds, upload_path, normalized_path, result_json, error_code, "
    "error_message, prompt, temperature, response_format, task"
)
_CHUNK_COLUMNS = (
    "job_id, ordinal, chunk_id, path, start_seconds, end_seconds, text, language, "
    "attempts, retryable_failures, completed_at"
)
CancelAction = Literal["unchanged", "queued_cancelled", "cancel_requested"]


class JobStatus(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


ALLOWED_TRANSITIONS: dict[JobStatus, frozenset[JobStatus]] = {
    JobStatus.QUEUED: frozenset({JobStatus.RUNNING, JobStatus.CANCELLED}),
    JobStatus.RUNNING: frozenset(
        {
            JobStatus.QUEUED,
            JobStatus.SUCCEEDED,
            JobStatus.FAILED,
            JobStatus.CANCELLED,
        }
    ),
    JobStatus.SUCCEEDED: frozenset(),
    JobStatus.FAILED: frozenset(),
    JobStatus.CANCELLED: frozenset(),
}


class JobNotFoundError(Exception):
    """Raised when a job record does not exist."""


class InvalidJobTransition(Exception):
    """Raised when a job state transition violates the state machine."""

    def __init__(self, job_id: str, current: JobStatus, target: JobStatus) -> None:
        super().__init__(
            f"job {job_id!r} cannot transition from {current.value} to {target.value}"
        )
        self.job_id = job_id
        self.current = current
        self.target = target


@dataclass(frozen=True)
class JobRecord:
    id: str
    owner: str
    model: str
    language: str | None
    adapter_options: dict[str, Any]
    status: JobStatus
    cancel_requested: bool
    created_at: float
    updated_at: float
    started_at: float | None
    finished_at: float | None
    expires_at: float | None
    duration_seconds: float | None
    upload_path: str | None
    normalized_path: str | None
    result: dict[str, Any] | None
    error_code: str | None
    error_message: str | None
    completed_chunks: int = 0
    total_chunks: int = 0
    request_id: str | None = None
    owner_key_id: str | None = None
    prompt: str | None = None
    temperature: float | None = None
    response_format: str = "json"
    task: str = "transcribe"


@dataclass(frozen=True)
class JobChunkRecord:
    job_id: str
    ordinal: int
    chunk_id: str
    path: str
    start: float
    end: float
    text: str | None
    language: str | None
    attempts: int
    retryable_failures: int
    completed_at: float | None

    @property
    def completed(self) -> bool:
        return self.completed_at is not None


@dataclass(frozen=True)
class ChunkPlanEntry:
    chunk_id: str
    path: str
    start: float
    end: float


@dataclass(frozen=True)
class CancelOutcome:
    job: JobRecord
    action: CancelAction


_MIGRATION_1 = (
    """
    CREATE TABLE jobs (
        id TEXT PRIMARY KEY,
        owner TEXT NOT NULL,
        model TEXT NOT NULL,
        language TEXT,
        adapter_options TEXT NOT NULL DEFAULT '{}',
        status TEXT NOT NULL CHECK (
            status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled')
        ),
        cancel_requested INTEGER NOT NULL DEFAULT 0,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        started_at REAL,
        finished_at REAL,
        expires_at REAL,
        duration_seconds REAL,
        upload_path TEXT,
        normalized_path TEXT,
        result_json TEXT,
        error_code TEXT,
        error_message TEXT
    )
    """,
    """
    CREATE INDEX idx_jobs_owner_created
        ON jobs (owner, created_at DESC)
    """,
    """
    CREATE INDEX idx_jobs_status_created
        ON jobs (status, created_at ASC)
    """,
    """
    CREATE TABLE job_chunks (
        job_id TEXT NOT NULL REFERENCES jobs(id) ON DELETE CASCADE,
        ordinal INTEGER NOT NULL,
        chunk_id TEXT NOT NULL,
        path TEXT NOT NULL,
        start_seconds REAL NOT NULL,
        end_seconds REAL NOT NULL,
        text TEXT,
        language TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        completed_at REAL,
        PRIMARY KEY (job_id, ordinal)
    )
    """,
)

_MIGRATION_2 = (
    """
    ALTER TABLE job_chunks
        ADD COLUMN retryable_failures INTEGER NOT NULL DEFAULT 0
    """,
)

_MIGRATION_3 = (
    """
    ALTER TABLE jobs
        ADD COLUMN request_id TEXT
    """,
)

_MIGRATION_4 = (
    """
    ALTER TABLE jobs
        ADD COLUMN prompt TEXT
    """,
    """
    ALTER TABLE jobs
        ADD COLUMN temperature REAL
    """,
    """
    ALTER TABLE jobs
        ADD COLUMN response_format TEXT NOT NULL DEFAULT 'json'
    """,
    """
    ALTER TABLE jobs
        ADD COLUMN task TEXT NOT NULL DEFAULT 'transcribe'
    """,
)

MIGRATIONS: tuple[tuple[int, tuple[str, ...]], ...] = (
    (1, _MIGRATION_1),
    (2, _MIGRATION_2),
    (3, _MIGRATION_3),
    (4, _MIGRATION_4),
)


class JobStore:
    """Thread-safe SQLite-backed job store with schema migrations.

    The SQLite file is created lazily on first use so a gateway that only serves
    synchronous requests does not add files to a fresh state directory.
    """

    def __init__(self, path: Path) -> None:
        self._path = path
        self._lock = threading.RLock()
        self._connection: sqlite3.Connection | None = None
        self._opened = False

    @property
    def path(self) -> Path:
        return self._path

    def exists(self) -> bool:
        return self._path.exists()

    def ensure_connection(self) -> None:
        with self._lock:
            self._ensure_connection()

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
            connection.execute("PRAGMA foreign_keys = ON")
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
        columns = {
            str(row["name"])
            for row in connection.execute("PRAGMA table_info(jobs)").fetchall()
        }
        if "owner_key_id" not in columns:
            connection.execute("ALTER TABLE jobs ADD COLUMN owner_key_id TEXT")
            connection.execute(
                "CREATE INDEX IF NOT EXISTS idx_jobs_owner_key "
                "ON jobs (owner_key_id, created_at DESC)"
            )

    def schema_version(self) -> int:
        with self._lock:
            connection = self._ensure_connection()
            return int(connection.execute("PRAGMA user_version").fetchone()[0])

    def health(self) -> bool:
        """Return whether the SQLite database is reachable and usable."""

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

    def count_by_status(
        self,
        *,
        owner: str | None = None,
        owner_key_id: str | None = None,
        model: str | None = None,
        status: JobStatus | None = None,
    ) -> dict[str, int]:
        counts = {item.value: 0 for item in JobStatus}
        if not self._path.exists() and self._connection is None:
            return counts
        clauses: list[str] = []
        parameters: list[Any] = []
        if owner is not None:
            clauses.append("owner = ?")
            parameters.append(owner)
        if owner_key_id is not None:
            clauses.append("owner_key_id = ?")
            parameters.append(owner_key_id)
        if model is not None:
            clauses.append("model = ?")
            parameters.append(model)
        if status is not None:
            clauses.append("status = ?")
            parameters.append(status.value)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        rows = self._read(
            f"SELECT status, COUNT(*) AS count FROM jobs {where} GROUP BY status",
            tuple(parameters),
        )
        for row in rows:
            status_name = str(row["status"])
            if status_name in counts:
                counts[status_name] = int(row["count"])
        return counts

    def close(self) -> None:
        with self._lock:
            if self._connection is not None:
                self._connection.close()
                self._connection = None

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

    def _read(self, sql: str, parameters: tuple[Any, ...]) -> list[sqlite3.Row]:
        with self._lock:
            connection = self._ensure_connection()
            return list(connection.execute(sql, parameters).fetchall())

    def _job_select(self) -> str:
        return (
            f"SELECT {_JOB_COLUMNS}, "
            "(SELECT COUNT(*) FROM job_chunks c WHERE c.job_id = j.id) AS total_chunks, "
            "(SELECT COUNT(*) FROM job_chunks c WHERE c.job_id = j.id "
            "AND c.completed_at IS NOT NULL) AS completed_chunks "
            "FROM jobs j "
        )

    def _row_to_job(self, row: sqlite3.Row) -> JobRecord:
        adapter_options_raw = row["adapter_options"]
        adapter_options = json.loads(adapter_options_raw) if adapter_options_raw else {}
        result_raw = row["result_json"]
        result = json.loads(result_raw) if result_raw else None
        return JobRecord(
            id=str(row["id"]),
            request_id=row["request_id"],
            owner=str(row["owner"]),
            owner_key_id=(
                str(row["owner_key_id"]) if row["owner_key_id"] is not None else None
            ),
            model=str(row["model"]),
            language=row["language"],
            adapter_options=adapter_options,
            status=JobStatus(str(row["status"])),
            cancel_requested=bool(row["cancel_requested"]),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
            started_at=(
                float(row["started_at"]) if row["started_at"] is not None else None
            ),
            finished_at=(
                float(row["finished_at"]) if row["finished_at"] is not None else None
            ),
            expires_at=(
                float(row["expires_at"]) if row["expires_at"] is not None else None
            ),
            duration_seconds=(
                float(row["duration_seconds"])
                if row["duration_seconds"] is not None
                else None
            ),
            upload_path=row["upload_path"],
            normalized_path=row["normalized_path"],
            result=result,
            error_code=row["error_code"],
            error_message=row["error_message"],
            completed_chunks=int(row["completed_chunks"]),
            total_chunks=int(row["total_chunks"]),
            prompt=row["prompt"],
            temperature=(
                float(row["temperature"])
                if row["temperature"] is not None
                else None
            ),
            response_format=str(row["response_format"] or "json"),
            task=str(row["task"] or "transcribe"),
        )

    def create_job(
        self,
        *,
        job_id: str,
        owner: str,
        model: str,
        language: str | None,
        adapter_options: dict[str, Any],
        created_at: float,
        upload_path: str,
        request_id: str | None = None,
        owner_key_id: str | None = None,
        prompt: str | None = None,
        temperature: float | None = None,
        response_format: str = "json",
        task: str = "transcribe",
    ) -> JobRecord:
        with self._transaction() as connection:
            connection.execute(
                "INSERT INTO jobs (id, request_id, owner, owner_key_id, model, language, "
                "adapter_options, status, cancel_requested, created_at, updated_at, "
                "upload_path, prompt, temperature, response_format, task) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?)",
                (
                    job_id,
                    request_id,
                    owner,
                    owner_key_id,
                    model,
                    language,
                    json.dumps(adapter_options, separators=(",", ":")),
                    JobStatus.QUEUED.value,
                    created_at,
                    created_at,
                    upload_path,
                    prompt,
                    temperature,
                    response_format,
                    task,
                ),
            )
        record = self.get_job(job_id)
        if record is None:
            raise JobNotFoundError(job_id)
        return record

    def get_job(self, job_id: str) -> JobRecord | None:
        rows = self._read(
            self._job_select() + "WHERE j.id = ?",
            (job_id,),
        )
        return self._row_to_job(rows[0]) if rows else None

    def get_job_for_owner(self, job_id: str, owner: str) -> JobRecord | None:
        rows = self._read(
            self._job_select() + "WHERE j.id = ? AND j.owner = ?",
            (job_id, owner),
        )
        return self._row_to_job(rows[0]) if rows else None

    def get_job_for_key(
        self, job_id: str, *, owner_key_id: str, fallback_label: str | None = None
    ) -> JobRecord | None:
        if fallback_label is None:
            rows = self._read(
                self._job_select() + "WHERE j.id = ? AND j.owner_key_id = ?",
                (job_id, owner_key_id),
            )
        else:
            rows = self._read(
                self._job_select()
                + "WHERE j.id = ? AND (j.owner_key_id = ? OR "
                "(j.owner_key_id IS NULL AND j.owner = ?))",
                (job_id, owner_key_id, fallback_label),
            )
        return self._row_to_job(rows[0]) if rows else None

    def backfill_owner_key_ids(self, label_to_key_id: dict[str, str]) -> int:
        if not label_to_key_id:
            return 0
        updated = 0
        with self._transaction() as connection:
            for label, key_id in label_to_key_id.items():
                cursor = connection.execute(
                    "UPDATE jobs SET owner_key_id = ? "
                    "WHERE owner_key_id IS NULL AND owner = ?",
                    (key_id, label),
                )
                updated += cursor.rowcount
        return updated

    def list_jobs(
        self,
        *,
        owner: str | None = None,
        owner_key_id: str | None = None,
        owner_label: str | None = None,
        status: JobStatus | None = None,
        model: str | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> tuple[list[JobRecord], int]:
        clauses: list[str] = []
        parameters: list[Any] = []
        if owner is not None:
            clauses.append("j.owner = ?")
            parameters.append(owner)
        if owner_key_id is not None:
            if owner_label is not None:
                clauses.append(
                    "(j.owner_key_id = ? OR (j.owner_key_id IS NULL AND j.owner = ?))"
                )
                parameters.extend([owner_key_id, owner_label])
            else:
                clauses.append("j.owner_key_id = ?")
                parameters.append(owner_key_id)
        if status is not None:
            clauses.append("j.status = ?")
            parameters.append(status.value)
        if model is not None:
            clauses.append("j.model = ?")
            parameters.append(model)
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        count_rows = self._read(
            f"SELECT COUNT(*) AS count FROM jobs j {where}",
            tuple(parameters),
        )
        total = int(count_rows[0]["count"])
        rows = self._read(
            self._job_select()
            + where
            + "ORDER BY j.created_at DESC, j.rowid DESC LIMIT ? OFFSET ?",
            (*parameters, limit, offset),
        )
        return [self._row_to_job(row) for row in rows], total

    def queued_job_ids(self) -> list[str]:
        rows = self._read(
            "SELECT id FROM jobs WHERE status = ? ORDER BY created_at ASC, rowid ASC",
            (JobStatus.QUEUED.value,),
        )
        return [str(row["id"]) for row in rows]

    def active_jobs(
        self,
        *,
        model: str | None = None,
        owner_key_id: str | None = None,
    ) -> list[JobRecord]:
        clauses = ["j.status IN (?, ?)"]
        parameters: list[Any] = [JobStatus.QUEUED.value, JobStatus.RUNNING.value]
        if model is not None:
            clauses.append("j.model = ?")
            parameters.append(model)
        if owner_key_id is not None:
            clauses.append("j.owner_key_id = ?")
            parameters.append(owner_key_id)
        rows = self._read(
            self._job_select()
            + "WHERE "
            + " AND ".join(clauses)
            + " ORDER BY j.created_at ASC, j.rowid ASC",
            tuple(parameters),
        )
        return [self._row_to_job(row) for row in rows]

    def active_job_ids(self) -> set[str]:
        rows = self._read(
            "SELECT id FROM jobs WHERE status IN (?, ?)",
            (JobStatus.QUEUED.value, JobStatus.RUNNING.value),
        )
        return {str(row["id"]) for row in rows}

    def transition(
        self,
        job_id: str,
        target: JobStatus,
        *,
        now: float,
        result: dict[str, Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        expires_at: float | None = None,
    ) -> JobRecord:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if row is None:
                raise JobNotFoundError(job_id)
            current = JobStatus(str(row["status"]))
            if target not in ALLOWED_TRANSITIONS[current]:
                raise InvalidJobTransition(job_id, current, target)
            finished_at = now if target in TERMINAL_STATUSES else None
            assignments = ["status = ?", "updated_at = ?"]
            parameters: list[Any] = [target.value, now]
            if target is JobStatus.RUNNING:
                assignments.append("started_at = COALESCE(started_at, ?)")
                parameters.append(now)
            if target is JobStatus.QUEUED:
                assignments.append("cancel_requested = 0")
            if target in TERMINAL_STATUSES:
                assignments.append("finished_at = ?")
                parameters.append(finished_at)
                assignments.append("expires_at = ?")
                parameters.append(expires_at)
                assignments.append("upload_path = NULL")
                assignments.append("normalized_path = NULL")
            if target is JobStatus.SUCCEEDED:
                assignments.append("result_json = ?")
                parameters.append(
                    json.dumps(result, separators=(",", ":")) if result is not None else None
                )
                assignments.append("error_code = NULL")
                assignments.append("error_message = NULL")
                if result is not None and isinstance(result.get("duration_seconds"), (int, float)):
                    assignments.append("duration_seconds = ?")
                    parameters.append(float(result["duration_seconds"]))
            elif target is JobStatus.FAILED:
                assignments.append("result_json = NULL")
                assignments.append("error_code = ?")
                parameters.append(error_code)
                assignments.append("error_message = ?")
                parameters.append(error_message)
            elif target is JobStatus.CANCELLED:
                assignments.append("result_json = NULL")
                assignments.append("error_code = NULL")
                assignments.append("error_message = NULL")
            parameters.append(job_id)
            connection.execute(
                f"UPDATE jobs SET {', '.join(assignments)} WHERE id = ?",
                tuple(parameters),
            )
        record = self.get_job(job_id)
        if record is None:
            raise JobNotFoundError(job_id)
        return record

    def recover_interrupted_jobs(self, now: float) -> list[str]:
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT id FROM jobs WHERE status = ? ORDER BY created_at ASC, rowid ASC",
                (JobStatus.RUNNING.value,),
            ).fetchall()
            job_ids = [str(row["id"]) for row in rows]
            if job_ids:
                connection.execute(
                    "UPDATE jobs SET status = ?, updated_at = ? WHERE status = ?",
                    (JobStatus.QUEUED.value, now, JobStatus.RUNNING.value),
                )
        return job_ids

    def claim_job(self, job_id: str, now: float) -> JobRecord | None:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if row is None or JobStatus(str(row["status"])) is not JobStatus.QUEUED:
                return None
            connection.execute(
                "UPDATE jobs SET status = ?, started_at = COALESCE(started_at, ?), "
                "updated_at = ? WHERE id = ?",
                (JobStatus.RUNNING.value, now, now, job_id),
            )
        return self.get_job(job_id)

    def set_normalized_audio(
        self,
        job_id: str,
        normalized_path: str,
        duration_seconds: float,
        now: float,
    ) -> bool:
        with self._transaction() as connection:
            cursor = connection.execute(
                "UPDATE jobs SET normalized_path = ?, upload_path = NULL, "
                "duration_seconds = ?, updated_at = ? WHERE id = ?",
                (normalized_path, duration_seconds, now, job_id),
            )
            return cursor.rowcount > 0

    def save_chunk_plan(
        self,
        job_id: str,
        chunks: list[ChunkPlanEntry],
        *,
        normalized_path: str,
        duration_seconds: float,
        now: float,
    ) -> list[JobChunkRecord]:
        with self._transaction() as connection:
            row = connection.execute(
                "SELECT status FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if row is None or JobStatus(str(row["status"])) is not JobStatus.RUNNING:
                raise JobNotFoundError(job_id)
            connection.execute(
                "UPDATE jobs SET normalized_path = ?, upload_path = NULL, "
                "duration_seconds = ?, updated_at = ? WHERE id = ?",
                (normalized_path, duration_seconds, now, job_id),
            )
            existing = connection.execute(
                "SELECT COUNT(*) AS count FROM job_chunks WHERE job_id = ?",
                (job_id,),
            ).fetchone()
            if int(existing["count"]) == 0:
                connection.executemany(
                    "INSERT INTO job_chunks (job_id, ordinal, chunk_id, path, "
                    "start_seconds, end_seconds) VALUES (?, ?, ?, ?, ?, ?)",
                    [
                        (
                            job_id,
                            ordinal,
                            chunk.chunk_id,
                            chunk.path,
                            chunk.start,
                            chunk.end,
                        )
                        for ordinal, chunk in enumerate(chunks)
                    ],
                )
        return self.get_chunks(job_id)

    def get_chunks(self, job_id: str) -> list[JobChunkRecord]:
        rows = self._read(
            f"SELECT {_CHUNK_COLUMNS} FROM job_chunks WHERE job_id = ? "
            "ORDER BY ordinal ASC",
            (job_id,),
        )
        return [
            JobChunkRecord(
                job_id=str(row["job_id"]),
                ordinal=int(row["ordinal"]),
                chunk_id=str(row["chunk_id"]),
                path=str(row["path"]),
                start=float(row["start_seconds"]),
                end=float(row["end_seconds"]),
                text=row["text"],
                language=row["language"],
                attempts=int(row["attempts"]),
                retryable_failures=int(row["retryable_failures"]),
                completed_at=(
                    float(row["completed_at"])
                    if row["completed_at"] is not None
                    else None
                ),
            )
            for row in rows
        ]

    def increment_chunk_attempt(self, job_id: str, ordinal: int, now: float) -> int:
        with self._transaction() as connection:
            job_row = connection.execute(
                "SELECT status FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if job_row is None:
                raise JobNotFoundError(job_id)
            chunk_row = connection.execute(
                "SELECT attempts FROM job_chunks WHERE job_id = ? AND ordinal = ?",
                (job_id, ordinal),
            ).fetchone()
            if chunk_row is None:
                raise JobNotFoundError(f"{job_id}:{ordinal}")
            attempts = int(chunk_row["attempts"]) + 1
            connection.execute(
                "UPDATE job_chunks SET attempts = ? WHERE job_id = ? AND ordinal = ?",
                (attempts, job_id, ordinal),
            )
            connection.execute(
                "UPDATE jobs SET updated_at = ? WHERE id = ?",
                (now, job_id),
            )
            return attempts

    def increment_chunk_failure(
        self, job_id: str, ordinal: int, now: float
    ) -> int:
        with self._transaction() as connection:
            job_row = connection.execute(
                "SELECT status FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if job_row is None:
                raise JobNotFoundError(job_id)
            chunk_row = connection.execute(
                "SELECT retryable_failures FROM job_chunks "
                "WHERE job_id = ? AND ordinal = ?",
                (job_id, ordinal),
            ).fetchone()
            if chunk_row is None:
                raise JobNotFoundError(f"{job_id}:{ordinal}")
            failures = int(chunk_row["retryable_failures"]) + 1
            connection.execute(
                "UPDATE job_chunks SET retryable_failures = ? "
                "WHERE job_id = ? AND ordinal = ?",
                (failures, job_id, ordinal),
            )
            connection.execute(
                "UPDATE jobs SET updated_at = ? WHERE id = ?",
                (now, job_id),
            )
            return failures

    def complete_chunk(
        self,
        job_id: str,
        ordinal: int,
        *,
        text: str,
        language: str | None,
        now: float,
    ) -> bool:
        with self._transaction() as connection:
            job_row = connection.execute(
                "SELECT status FROM jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
            if job_row is None:
                return False
            cursor = connection.execute(
                "UPDATE job_chunks SET text = ?, language = ?, completed_at = ? "
                "WHERE job_id = ? AND ordinal = ?",
                (text, language, now, job_id, ordinal),
            )
            if cursor.rowcount == 0:
                return False
            connection.execute(
                "UPDATE jobs SET updated_at = ? WHERE id = ?",
                (now, job_id),
            )
            return True

    def cancel_job(
        self,
        job_id: str,
        *,
        owner: str | None = None,
        owner_key_id: str | None = None,
        now: float,
        retention_seconds: float,
    ) -> CancelOutcome | None:
        clause = "id = ?"
        parameters: list[Any] = [job_id]
        if owner is not None:
            clause += " AND owner = ?"
            parameters.append(owner)
        if owner_key_id is not None:
            clause += " AND owner_key_id = ?"
            parameters.append(owner_key_id)
        with self._transaction() as connection:
            row = connection.execute(
                f"SELECT status, cancel_requested FROM jobs WHERE {clause}",
                tuple(parameters),
            ).fetchone()
            if row is None:
                return None
            current = JobStatus(str(row["status"]))
            if current in TERMINAL_STATUSES:
                job = self.get_job(job_id)
                if job is None:
                    return None
                return CancelOutcome(job=job, action="unchanged")
            if current is JobStatus.QUEUED:
                connection.execute(
                    "UPDATE jobs SET status = ?, cancel_requested = 1, updated_at = ?, "
                    "finished_at = ?, expires_at = ?, upload_path = NULL, "
                    "normalized_path = NULL WHERE id = ?",
                    (
                        JobStatus.CANCELLED.value,
                        now,
                        now,
                        now + retention_seconds,
                        job_id,
                    ),
                )
                job = self.get_job(job_id)
                if job is None:
                    return None
                return CancelOutcome(job=job, action="queued_cancelled")
            if not row["cancel_requested"]:
                connection.execute(
                    "UPDATE jobs SET cancel_requested = 1, updated_at = ? WHERE id = ?",
                    (now, job_id),
                )
            job = self.get_job(job_id)
            if job is None:
                return None
            return CancelOutcome(job=job, action="cancel_requested")

    def delete_job(
        self,
        job_id: str,
        *,
        owner: str | None = None,
        owner_key_id: str | None = None,
    ) -> JobRecord | None:
        clause = "id = ?"
        parameters: list[Any] = [job_id]
        if owner is not None:
            clause += " AND owner = ?"
            parameters.append(owner)
        if owner_key_id is not None:
            clause += " AND owner_key_id = ?"
            parameters.append(owner_key_id)
        with self._transaction() as connection:
            row = connection.execute(
                f"SELECT id FROM jobs WHERE {clause}",
                tuple(parameters),
            ).fetchone()
            if row is None:
                return None
            existing = self.get_job(job_id)
            connection.execute(
                f"DELETE FROM jobs WHERE {clause}",
                tuple(parameters),
            )
            return existing

    def delete_expired(self, now: float, *, retention_seconds: float) -> list[str]:
        with self._transaction() as connection:
            rows = connection.execute(
                "SELECT id FROM jobs WHERE status IN (?, ?, ?) AND ("
                "(expires_at IS NOT NULL AND expires_at <= ?) OR "
                "(expires_at IS NULL AND finished_at IS NOT NULL AND finished_at + ? <= ?)"
                ")",
                (
                    JobStatus.SUCCEEDED.value,
                    JobStatus.FAILED.value,
                    JobStatus.CANCELLED.value,
                    now,
                    retention_seconds,
                    now,
                ),
            ).fetchall()
            job_ids = [str(row["id"]) for row in rows]
            if job_ids:
                placeholders = ", ".join("?" for _ in job_ids)
                connection.execute(
                    f"DELETE FROM jobs WHERE id IN ({placeholders})",
                    tuple(job_ids),
                )
            return job_ids


__all__ = [
    "ALLOWED_TRANSITIONS",
    "CancelAction",
    "CancelOutcome",
    "ChunkPlanEntry",
    "InvalidJobTransition",
    "JobChunkRecord",
    "JobNotFoundError",
    "JobRecord",
    "JobStatus",
    "JobStore",
    "JOBS_DATABASE_NAME",
    "MIGRATIONS",
    "SCHEMA_VERSION",
    "TERMINAL_STATUSES",
]
