"""Unit tests for the gateway control store, keys, audit, and job ownership."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from pydantic import SecretStr

from asr_gateway.config import ApiKeySettings, ApiPrincipal
from asr_gateway.control_store import CONTROL_DATABASE_NAME, ControlStore
from asr_gateway.job_store import JOBS_DATABASE_NAME, JobStatus, JobStore
from asr_gateway.keys import (
    DEFAULT_KEY_RATE_LIMIT,
    DEFAULT_ROTATION_GRACE_SECONDS,
    MAX_ROTATION_GRACE_SECONDS,
    KeyError_,
    KeyService,
    hash_key,
    parse_expiry,
)


def _canonicalize(references: list[str] | None) -> list[str] | None:
    if references is None:
        return None
    aliases = {"echo": "fake-echo"}
    cleaned = list(dict.fromkeys(aliases.get(item, item) for item in references))
    unknown = [item for item in cleaned if item not in {"fake-echo", "other-model"}]
    if unknown:
        raise ValueError(f"unknown model reference(s): {unknown!r}")
    return cleaned


def _service(path: Path, clock: list[float]) -> KeyService:
    store = ControlStore(path, clock=lambda: clock[0])
    return KeyService(
        store,
        clock=lambda: clock[0],
        canonicalize_models=_canonicalize,
    )


def _definition(model_id: str = "fake-echo", enabled: bool = True) -> dict[str, object]:
    return {
        "id": model_id,
        "aliases": [],
        "adapter": "fake",
        "path": "/models/fake-echo",
        "worker_url": "http://worker:9002",
        "gpu_ids": [0],
        "gpu_memory_utilization": 0.9,
        "tensor_parallel_size": 1,
        "preload": False,
        "idle_ttl_seconds": 900,
        "chunk_max_seconds": 30.0,
        "languages": ["en"],
        "capabilities": {"segments": True},
        "worker_concurrency": 1,
        "adapter_options": {},
        "enabled": enabled,
    }


def test_control_store_migrates_seeds_once_and_persists_state(tmp_path: Path) -> None:
    path = tmp_path / CONTROL_DATABASE_NAME
    store = ControlStore(path, clock=lambda: 100.0)
    assert store.schema_version() == 1
    assert store.seed_models([_definition(), _definition("other-model", False)]) is True
    assert store.seed_models([_definition("different-model")]) is False
    models = store.list_models()
    assert [model.id for model in models] == ["fake-echo", "other-model"]
    assert models[0].enabled is True
    assert models[1].enabled is False
    assert models[0].in_toml is True
    assert models[0].definition["path"] == "/models/fake-echo"
    assert "enabled" not in models[0].definition

    store.set_model_enabled("fake-echo", False)
    store.bump_catalog_generation()
    store.bump_catalog_generation()
    store.set_meta("custom", "value")
    store.close()
    assert path.is_file()

    reopened = ControlStore(path)
    assert reopened.schema_version() == 1
    assert reopened.seed_models([_definition("ignored-after-reopen")]) is False
    assert reopened.catalog_generation() == 2
    assert reopened.allow_gpu_oversubscription() is False
    assert reopened.get_meta("custom") == "value"
    assert reopened.get_model("fake-echo") is not None
    assert reopened.get_model("fake-echo").enabled is False  # type: ignore[union-attr]
    assert reopened.get_model("other-model") is not None
    assert reopened.health() is True
    reopened.close()


def test_key_service_create_auth_edit_rotation_and_expiry(tmp_path: Path) -> None:
    now = [1_700_000_000.0]
    service = _service(tmp_path / CONTROL_DATABASE_NAME, now)
    expired_keys: list[str] = []
    service.set_on_expired(lambda record: expired_keys.append(record.id))

    record, token = service.create(
        label="  client-a  ",
        allowed_models=["echo", "fake-echo", "other-model"],
        actor_label="admin",
    )
    assert token.startswith(f"asr_{record.id}_")
    assert record.id != record.label and len(record.id) == 12
    assert record.label == "client-a"
    assert record.allowed_models == ["fake-echo", "other-model"]
    assert record.rate_limit_per_minute == DEFAULT_KEY_RATE_LIMIT
    assert record.prefix == f"asr_{record.id}_"
    assert token.endswith(record.last4)
    assert record.source == "admin"
    assert record.created_by == "admin"
    stored = service.store.get_key(record.id)
    assert stored is not None
    assert stored.key_hash == hash_key(token)
    assert token not in stored.key_hash
    public = stored.public_dict(now[0])
    assert "key" not in public and "key_hash" not in public

    auth = service.authenticate(token)
    assert auth is not None and not auth.expired
    assert auth.principal.key_id == record.id
    assert auth.principal.label == "client-a"
    assert auth.principal.allowed_models == frozenset({"fake-echo", "other-model"})
    assert auth.principal.allows_model("fake-echo")
    assert not auth.principal.allows_model("unknown")
    assert service.authenticate("asr_deadbeef0000_wrong") is None

    edited = service.edit(
        record.id,
        label="client-b",
        allowed_models=[],
        rate_limit_per_minute=7,
        expires_at="2030-01-01T00:00:00Z",
    )
    assert edited.label == "client-b"
    assert edited.allowed_models == []
    assert edited.rate_limit_per_minute == 7
    assert edited.expires_at is not None and edited.expires_at > now[0]
    # Empty allowlist disallows every model.
    auth_edit = service.authenticate(token)
    assert auth_edit is not None
    assert auth_edit.principal.allowed_models == frozenset()
    assert not auth_edit.principal.allows_model("fake-echo")

    with pytest.raises(KeyError_):
        service.create(label="")
    with pytest.raises(KeyError_, match="unknown model"):
        service.create(label="bad", allowed_models=["nope"])
    with pytest.raises(KeyError_):
        service.create(label="bad-rate", rate_limit_per_minute=0)
    with pytest.raises(KeyError_):
        service.create(label="past", expires_at=now[0] - 1)

    # Default rotation grace keeps the old secret valid alongside the new one.
    rotated, new_token = service.rotate(record.id)
    assert new_token != token
    assert rotated.id == record.id
    assert rotated.previous_valid_until == now[0] + DEFAULT_ROTATION_GRACE_SECONDS
    assert rotated.rotation_active(now[0]) is True
    assert service.authenticate(token) is not None
    assert service.authenticate(new_token) is not None
    assert rotated.public_dict(now[0])["rotation"]["active"] is True

    now[0] += MAX_ROTATION_GRACE_SECONDS
    assert service.authenticate(token) is None
    assert service.authenticate(new_token) is not None

    # Early rotation revoke invalidates the previous secret immediately.
    second, third_token = service.rotate(record.id, grace_seconds=3600)
    assert service.authenticate(new_token) is not None
    service.revoke_rotation(record.id)
    assert service.authenticate(new_token) is None
    assert service.authenticate(third_token) is not None
    assert second.previous_valid_until is not None

    # Immediate rotation invalidates the old secret right away.
    immediate, fourth_token = service.rotate(record.id, grace_seconds=0)
    assert immediate.previous_key_hash is None
    assert service.authenticate(third_token) is None
    assert service.authenticate(fourth_token) is not None

    with pytest.raises(KeyError_, match="between 0"):
        service.rotate(record.id, grace_seconds=-1)
    with pytest.raises(KeyError_, match="between 0"):
        service.rotate(record.id, grace_seconds=MAX_ROTATION_GRACE_SECONDS + 1)

    # Time expiry rejects authentication once and audits it once.
    expiring, expiring_token = service.create(
        label="expiring", expires_at=now[0] + 100
    )
    now[0] += 101
    expired_auth = service.authenticate(expiring_token)
    assert expired_auth is not None and expired_auth.expired is True
    assert expired_keys == [expiring.id]
    again = service.authenticate(expiring_token)
    assert again is not None and again.expired is True
    assert expired_keys == [expiring.id]
    audit_result = service.audit_expired()
    assert audit_result == []
    listed = service.get(expiring.id)
    assert listed.expiry_audited_at == now[0]

    # Revoked tombstone rejects old and rotated secrets and is retained.
    service.revoke(record.id, actor_label="admin", reason="compromised")
    assert service.authenticate(fourth_token) is None
    tombstone = service.get(record.id)
    assert tombstone.revoked_at == now[0]
    assert tombstone.revoked_by == "admin"
    assert tombstone.revocation_reason == "compromised"
    assert tombstone.status(now[0]) == "revoked"
    with pytest.raises(KeyError_, match="cannot be edited"):
        service.edit(record.id, label="nope")
    with pytest.raises(KeyError_, match="cannot be rotated"):
        service.rotate(record.id)


def test_key_service_legacy_import_only_into_empty_table_once(tmp_path: Path) -> None:
    now = [1000.0]
    service = _service(tmp_path / CONTROL_DATABASE_NAME, now)
    legacy = [
        ApiKeySettings(label="default", key=SecretStr("legacy-key-default")),
        ApiKeySettings(
            label="limited",
            key=SecretStr("legacy-key-limited"),
            allowed_models=["echo"],
            rate_limit_per_minute=3,
        ),
    ]
    audits: list[dict[str, object]] = []

    def audit(**kwargs: object) -> None:
        audits.append(kwargs)

    first = service.import_legacy_keys(legacy, audit=audit)
    assert [label for label, _key_id in first.imported] == ["default", "limited"]
    assert first.notice is not None
    assert first.notice["count"] == 2
    assert service.store.get_meta("legacy_keys_imported_at") == "1000.0"
    assert audits == [
        {
            "action": "keys.legacy_import",
            "target": None,
            "outcome": "success",
            "detail": {"imported": 2},
        }
    ]
    default_record = service.authenticate("legacy-key-default")
    limited_record = service.authenticate("legacy-key-limited")
    assert default_record is not None and limited_record is not None
    assert default_record.record.source == "legacy"
    assert len(default_record.record.id) == 12
    assert default_record.record.allowed_models is None
    assert limited_record.record.allowed_models == ["fake-echo"]
    assert limited_record.record.rate_limit_per_minute == 3
    assert service.store.key_count() == 2

    # A second startup does not re-import edited labels or duplicate keys.
    service.create(label="admin-created")
    second = service.import_legacy_keys(legacy, audit=audit)
    assert second.imported == []
    assert second.notice is None
    assert service.store.key_count() == 3
    assert len(audits) == 1

    # Rotation preserves the 12-hex legacy key ID and the new format.
    rotated, token = service.rotate(default_record.record.id)
    assert rotated.id == default_record.record.id
    assert token.startswith(f"asr_{rotated.id}_")
    assert service.authenticate(token) is not None


def test_legacy_import_skips_non_empty_key_table(tmp_path: Path) -> None:
    now = [1000.0]
    service = _service(tmp_path / CONTROL_DATABASE_NAME, now)
    service.create(label="existing")
    result = service.import_legacy_keys(
        [ApiKeySettings(label="legacy", key=SecretStr("legacy-key"))]
    )
    assert result.imported == []
    assert result.notice is None
    assert service.store.key_count() == 1
    assert service.authenticate("legacy-key") is None


def test_parse_expiry_and_public_key_statuses() -> None:
    assert parse_expiry(None) is None
    assert parse_expiry("") is None
    assert parse_expiry(123) == 123.0
    assert parse_expiry("123") == 123.0
    parsed = parse_expiry("2030-01-01T00:00:00Z")
    assert parsed is not None
    assert parse_expiry("2030-01-01T00:00:00+00:00") == parsed
    assert parse_expiry("2030-01-01T01:00:00+01:00") == parsed
    with pytest.raises(KeyError_):
        parse_expiry("not-a-date")
    with pytest.raises(KeyError_):
        parse_expiry(True)

    store = ControlStore(Path("/unused/is/not/control.sqlite3"))
    assert store.path.name == "control.sqlite3"


def test_job_store_owner_backfill_and_key_scoped_queries(tmp_path: Path) -> None:
    path = tmp_path / JOBS_DATABASE_NAME
    store = JobStore(path)
    record = store.create_job(
        job_id="job-1",
        owner="legacy-label",
        model="fake-echo",
        language=None,
        adapter_options={},
        created_at=10.0,
        upload_path=str(tmp_path / "upload.wav"),
        request_id="req-1",
    )
    assert store.schema_version() == 3
    assert record.owner_key_id is None
    assert store.get_job_for_key("job-1", owner_key_id="abcdef123456") is None
    assert (
        store.get_job_for_key(
            "job-1", owner_key_id="abcdef123456", fallback_label="legacy-label"
        )
        is not None
    )

    assert store.backfill_owner_key_ids({"legacy-label": "abcdef123456"}) == 1
    migrated = store.get_job("job-1")
    assert migrated is not None and migrated.owner_key_id == "abcdef123456"
    assert store.backfill_owner_key_ids({"legacy-label": "other"}) == 0
    assert store.get_job_for_key("job-1", owner_key_id="abcdef123456") is not None
    assert store.get_job_for_key("job-1", owner_key_id="other") is None
    assert store.get_job_for_owner("job-1", "legacy-label") is not None

    # Label reuse with a different key ID does not inherit old jobs.
    store.create_job(
        job_id="job-2",
        owner="legacy-label",
        owner_key_id="111122223333",
        model="fake-echo",
        language=None,
        adapter_options={},
        created_at=20.0,
        upload_path=str(tmp_path / "upload2.wav"),
    )
    first_key_jobs, total = store.list_jobs(
        owner_key_id="abcdef123456", owner_label="legacy-label"
    )
    assert total == 1
    assert [job.id for job in first_key_jobs] == ["job-1"]
    second_key_jobs, _ = store.list_jobs(
        owner_key_id="111122223333", owner_label="legacy-label"
    )
    assert [job.id for job in second_key_jobs] == ["job-2"]
    assert store.count_by_status(owner_key_id="111122223333")["queued"] == 1

    outcome = store.cancel_job(
        "job-1",
        owner_key_id="abcdef123456",
        now=30.0,
        retention_seconds=100.0,
    )
    assert outcome is not None
    assert outcome.action == "queued_cancelled"
    assert outcome.job.status is JobStatus.CANCELLED
    assert store.get_job("job-1").status is JobStatus.CANCELLED  # type: ignore[union-attr]

    deleted = store.delete_job("job-2", owner_key_id="111122223333")
    assert deleted is not None and deleted.id == "job-2"
    assert store.get_job("job-2") is None
    assert store.delete_job("job-2") is None
    store.close()


def test_job_store_adds_owner_key_id_to_existing_schema_v3_database(tmp_path: Path) -> None:
    path = tmp_path / JOBS_DATABASE_NAME
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA user_version = 3")
    connection.execute(
        "CREATE TABLE jobs (id TEXT PRIMARY KEY, request_id TEXT, owner TEXT NOT NULL, "
        "model TEXT NOT NULL, language TEXT, adapter_options TEXT NOT NULL DEFAULT '{}', "
        "status TEXT NOT NULL, "
        "cancel_requested INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, "
        "updated_at REAL NOT NULL, started_at REAL, finished_at REAL, expires_at REAL, "
        "duration_seconds REAL, upload_path TEXT, normalized_path TEXT, result_json TEXT, "
        "error_code TEXT, error_message TEXT)"
    )
    connection.execute(
        "CREATE TABLE job_chunks (job_id TEXT NOT NULL, ordinal INTEGER NOT NULL, "
        "chunk_id TEXT NOT NULL, path TEXT NOT NULL, start_seconds REAL NOT NULL, "
        "end_seconds REAL NOT NULL, text TEXT, language TEXT, attempts INTEGER NOT NULL "
        "DEFAULT 0, retryable_failures INTEGER NOT NULL DEFAULT 0, completed_at REAL, "
        "PRIMARY KEY (job_id, ordinal))"
    )
    connection.execute(
        "INSERT INTO jobs (id, owner, model, adapter_options, status, created_at, updated_at) "
        "VALUES ('old-job', 'default', 'fake-echo', '{}', 'succeeded', 1, 2)"
    )
    connection.commit()
    connection.close()

    store = JobStore(path)
    assert store.schema_version() == 3
    record = store.get_job("old-job")
    assert record is not None
    assert record.owner_key_id is None
    assert store.backfill_owner_key_ids({"default": "abc123abc123"}) == 1
    assert store.get_job("old-job").owner_key_id == "abc123abc123"  # type: ignore[union-attr]
    store.close()


def test_principal_allows_model_ids_and_aliases() -> None:
    principal = ApiPrincipal(label="x", allowed_models=frozenset({"alias"}))
    assert principal.allows_model("real", ["alias"])
    assert not principal.allows_model("real", ["other"])
    assert ApiPrincipal(label="x").allows_model("anything")
