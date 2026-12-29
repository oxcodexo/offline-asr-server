"""Unit tests for admin sessions, proxy handling, and audit retention."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from asr_gateway.admin_sessions import AdminSessionManager, resolve_client_ip
from asr_gateway.audit import AuditService
from asr_gateway.config import AdminSettings
from asr_gateway.control_store import ControlStore


def test_admin_session_manager_idle_absolute_timeouts_and_logout_all() -> None:
    now = [1000.0]
    manager = AdminSessionManager(
        idle_timeout_seconds=10.0,
        absolute_timeout_seconds=25.0,
        login_max_failures=2,
        login_window_seconds=30.0,
        clock=lambda: now[0],
    )
    session = manager.create_session("admin")
    assert manager.get_session(session.session_id) is not None
    now[0] += 9.0
    assert manager.get_session(session.session_id) is not None
    now[0] += 9.0
    # Last access restarted the idle clock, so the session is still valid.
    assert manager.get_session(session.session_id) is not None
    now[0] += 11.0
    assert manager.get_session(session.session_id) is None

    second = manager.create_session("admin")
    now[0] += 9.0
    assert manager.get_session(second.session_id) is not None
    now[0] += 9.0
    assert manager.get_session(second.session_id) is not None
    now[0] += 9.0
    # Sliding idle timeout did not prevent the absolute timeout.
    assert manager.get_session(second.session_id) is None

    first = manager.create_session("admin")
    other = manager.create_session("admin")
    assert manager.logout_all() == 2
    assert manager.get_session(first.session_id) is None
    assert manager.get_session(other.session_id) is None
    assert manager.delete_session(first.session_id) is None


def test_login_rate_limit_window_and_success_reset() -> None:
    now = [100.0]
    manager = AdminSessionManager(
        idle_timeout_seconds=10.0,
        absolute_timeout_seconds=30.0,
        login_max_failures=2,
        login_window_seconds=10.0,
        clock=lambda: now[0],
    )
    assert manager.login_retry_after("1.2.3.4") is None
    manager.record_login_failure("1.2.3.4")
    assert manager.login_retry_after("1.2.3.4") is None
    manager.record_login_failure("1.2.3.4")
    retry = manager.login_retry_after("1.2.3.4")
    assert retry == 10
    assert manager.login_retry_after("5.6.7.8") is None
    now[0] += 10.0
    assert manager.login_retry_after("1.2.3.4") is None
    manager.record_login_failure("1.2.3.4")
    manager.record_login_success("1.2.3.4")
    assert manager.login_retry_after("1.2.3.4") is None


def test_resolve_client_ip_only_honors_forwarded_headers_from_trusted_proxies() -> None:
    settings = AdminSettings(trusted_proxies=["10.0.0.0/8", "172.16.0.0/12"])
    request = SimpleNamespace(
        client=SimpleNamespace(host="203.0.113.9"),
        headers={"x-forwarded-for": "198.51.100.7"},
    )
    assert resolve_client_ip(request, settings) == "203.0.113.9"  # type: ignore[arg-type]

    trusted = SimpleNamespace(
        client=SimpleNamespace(host="10.1.2.3"),
        headers={"x-forwarded-for": "198.51.100.7, 10.4.5.6"},
    )
    assert resolve_client_ip(trusted, settings) == "198.51.100.7"  # type: ignore[arg-type]

    all_trusted = SimpleNamespace(
        client=SimpleNamespace(host="10.1.2.3"),
        headers={"x-forwarded-for": "10.4.5.6, 172.16.0.2"},
    )
    assert resolve_client_ip(all_trusted, settings) == "10.4.5.6"  # type: ignore[arg-type]

    missing = SimpleNamespace(
        client=SimpleNamespace(host="10.1.2.3"), headers={}
    )
    assert resolve_client_ip(missing, settings) == "10.1.2.3"  # type: ignore[arg-type]
    invalid = SimpleNamespace(
        client=SimpleNamespace(host="not-an-ip"), headers={}
    )
    assert resolve_client_ip(invalid, settings) == "not-an-ip"  # type: ignore[arg-type]


def test_audit_service_retention_filters_and_redaction(tmp_path: Path) -> None:
    now = [1_000_000.0]
    store = ControlStore(tmp_path / "control.sqlite3", clock=lambda: now[0])
    audit = AuditService(
        store,
        retention_days=2,
        max_rows=3,
        clock=lambda: now[0],
    )
    audit.record(
        actor_label="admin",
        session_id="sess-1",
        action="auth.login",
        target="127.0.0.1",
        detail={"key": "secret-value", "nested": {"api_key": "abc", "ok": 1}},
    )
    audit.record(
        actor_label="admin",
        action="models.enable",
        target="fake-echo",
        outcome="failure",
        detail={"error": "bad"},
    )
    entries, total = audit.list()
    assert total == 2
    assert entries[0].action == "models.enable"
    assert entries[1].detail["key"] == "[redacted]"
    assert entries[1].detail["nested"] == {"api_key": "[redacted]", "ok": 1}
    filtered, total = audit.list(action="auth.", actor_label="admin", outcome="success")
    assert total == 1
    assert filtered[0].session_id == "sess-1"
    assert audit.list(target="fake-echo")[1] == 1
    assert audit.list(since=now[0] + 1)[1] == 0

    # Max rows bounds the table, keeping the newest entries.
    now[0] += 1.0
    for index in range(4):
        audit.record(
            actor_label="admin",
            action=f"action.{index}",
            target=str(index),
        )
    bounded, total = audit.list(limit=10)
    assert total == 3
    assert [entry.action for entry in bounded] == ["action.3", "action.2", "action.1"]
    assert callable(audit.record)

    # Retention days removes entries older than the cutoff.
    now[0] += 3 * 86400.0
    audit.record(actor_label="admin", action="fresh", target="now")
    after, total = audit.list(limit=10)
    assert total == 1
    assert after[0].action == "fresh"
    store.close()


def test_audit_legacy_notice_acknowledgement(tmp_path: Path) -> None:
    store = ControlStore(tmp_path / "control.sqlite3")
    store.set_meta(
        "legacy_import_notice",
        '{"kind":"legacy_keys_imported","count":2,"at":1,"acknowledged":false}',
    )
    audit = AuditService(store, retention_days=90, max_rows=100, clock=lambda: 1.0)
    notice: dict[str, Any] | None = audit.legacy_notice()
    assert notice is not None and notice["count"] == 2
    audit.acknowledge_legacy_notice()
    assert audit.legacy_notice() is None
    store.close()
