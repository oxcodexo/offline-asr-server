"""Integration tests for the admin JSON API, SSR UI, sessions, and security."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from fastapi.testclient import TestClient

from asr_gateway import create_app
from tests.support import (
    GatewayFiles,
    WholeAudioSpeechDetector,
    block_fake_worker,
    generate_audio,
    release_fake_worker,
    write_gateway_files,
)

ADMIN_KEY_VALUE = "sk-test-admin-key"
LIMITED_KEY = "sk-limited-key"
LIMITED_HEADERS = {"Authorization": f"Bearer {LIMITED_KEY}"}
ADMIN_HEADERS = {"Authorization": f"Bearer {ADMIN_KEY_VALUE}"}

_CSRF_RE = re.compile(r'name="_csrf"\s+value="([^"]+)"')


def _csrf(html: str) -> str:
    match = _CSRF_RE.search(html)
    assert match is not None, "CSRF token not found in page"
    return match.group(1)


def _app(tmp_path: Path, worker_url: str, **kwargs: Any) -> FastAPI:
    files: GatewayFiles = write_gateway_files(
        tmp_path / "gateway",
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
        api_keys=[
            {
                "label": "tests",
                "key": "sk-primary-key",
                "rate_limit_per_minute": 100_000,
            },
            {
                "label": "limited",
                "key": LIMITED_KEY,
                "allowed_models": ["fake-echo"],
                "rate_limit_per_minute": 100_000,
            },
        ],
        **kwargs,
    )
    return create_app(
        files.config,
        files.secrets,
        vad_detector=WholeAudioSpeechDetector(),
    )


def _two_model_manifest(files: Any, worker_url: str) -> None:
    model_path = files.model_path
    second_path = model_path.parent / "second-model"
    second_path.mkdir(parents=True, exist_ok=True)
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        'aliases = ["echo"]\n'
        'adapter = "fake"\n'
        f"path = {json.dumps(str(model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n'
        "capabilities = { segments = true }\n"
        "\n[[models]]\n"
        'id = "second-model"\n'
        "enabled = false\n"
        'aliases = ["second"]\n'
        'adapter = "fake"\n'
        f"path = {json.dumps(str(second_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n'
        "capabilities = { segments = true }\n",
        encoding="utf-8",
    )


def test_admin_json_api_models_enable_disable_and_public_allowlist(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
        api_keys=[
            {
                "label": "limited",
                "key": LIMITED_KEY,
                "allowed_models": ["second-model"],
                "rate_limit_per_minute": 100_000,
            },
            {
                "label": "all",
                "key": "sk-all-key",
                "rate_limit_per_minute": 100_000,
            },
        ],
    )
    _two_model_manifest(files, worker_url)
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    with TestClient(app) as client:
        overview = client.get("/v1/admin/overview", headers=ADMIN_HEADERS)
        assert overview.status_code == 200, overview.text
        overview_body = overview.json()
        assert overview_body["object"] == "overview"
        assert overview_body["models"] == {
            "total": 2,
            "enabled": 1,
            "disabled": 1,
            "not_in_toml": 0,
        }
        assert overview_body["catalog"]["generation"] == 0
        assert overview_body["keys"]["total"] == 2
        assert overview_body["legacy_notice"]["count"] == 2
        assert "secret" not in json.dumps(overview_body).lower()

        catalog = client.get("/v1/admin/models/catalog", headers=ADMIN_HEADERS)
        assert catalog.status_code == 200
        catalog_body = catalog.json()
        assert catalog_body["total"] == 2
        assert [model["id"] for model in catalog_body["data"]] == [
            "fake-echo",
            "second-model",
        ]
        assert catalog_body["catalog"]["generation"] == 0
        assert catalog_body["catalog"]["sync"]["synchronized"] is True

        # An allowlist entry for a disabled model exposes nothing until enabled.
        limited_models = client.get("/v1/models", headers=LIMITED_HEADERS)
        assert limited_models.status_code == 200
        assert limited_models.json()["data"] == []
        all_models = client.get(
            "/v1/models", headers={"Authorization": "Bearer sk-all-key"}
        )
        assert [model["id"] for model in all_models.json()["data"]] == ["fake-echo"]

        enabled = client.post(
            "/v1/admin/models/second/enable", headers=ADMIN_HEADERS
        )
        assert enabled.status_code == 200, enabled.text
        enabled_body = enabled.json()
        assert enabled_body["id"] == "second-model"
        assert enabled_body["enabled"] is True
        assert enabled_body["status"] == "enabled"

        # The allowlist reference is retained while disabled and restored on enable.
        limited_again = client.get("/v1/models", headers=LIMITED_HEADERS)
        assert [model["id"] for model in limited_again.json()["data"]] == [
            "second-model"
        ]
        all_again = client.get(
            "/v1/models", headers={"Authorization": "Bearer sk-all-key"}
        )
        assert [model["id"] for model in all_again.json()["data"]] == [
            "fake-echo",
            "second-model",
        ]

        single = client.get(
            "/v1/admin/models/catalog/second", headers=ADMIN_HEADERS
        )
        assert single.status_code == 200
        assert single.json()["definition"]["adapter"] == "fake"

        disabled = client.post(
            "/v1/admin/models/second-model/disable", headers=ADMIN_HEADERS
        )
        assert disabled.status_code == 200
        assert disabled.json()["enabled"] is False

        force = client.post(
            "/v1/admin/models/second-model/force-stop", headers=ADMIN_HEADERS
        )
        assert force.status_code == 200
        assert force.json()["enabled"] is False

        missing = client.post(
            "/v1/admin/models/nope/enable", headers=ADMIN_HEADERS
        )
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "model_not_found"

        audit = client.get("/v1/admin/audit?action=models.", headers=ADMIN_HEADERS)
        actions = [entry["action"] for entry in audit.json()["data"]]
        assert "models.enable" in actions
        assert "models.disable" in actions
        assert "models.force_stop" in actions


def test_admin_json_api_key_lifecycle_and_legacy_notice(
    tmp_path: Path, worker_url: str
) -> None:
    app = _app(tmp_path, worker_url)
    with TestClient(app) as client:
        listing = client.get("/v1/admin/keys", headers=ADMIN_HEADERS)
        assert listing.status_code == 200
        body = listing.json()
        assert body["total"] == 2
        assert body["legacy_notice"]["kind"] == "legacy_keys_imported"
        assert all("key" not in record for record in body["data"])
        assert all("key_hash" not in record for record in body["data"])

        created = client.post(
            "/v1/admin/keys",
            headers=ADMIN_HEADERS,
            json={
                "label": "ci-client",
                "allowed_models": ["fake-echo"],
                "rate_limit_per_minute": 7,
            },
        )
        assert created.status_code == 201, created.text
        created_body = created.json()
        key_id = created_body["id"]
        token = created_body["key"]
        assert token.startswith(f"asr_{key_id}_")
        assert created_body["allowed_models"] == ["fake-echo"]
        assert created_body["rate_limit_per_minute"] == 7
        assert created_body["status"] == "active"

        # The secret appears once and is never returned again.
        fetched = client.get(f"/v1/admin/keys/{key_id}", headers=ADMIN_HEADERS)
        assert fetched.status_code == 200
        assert "key" not in fetched.json()
        assert token not in fetched.text

        public = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {token}"}
        )
        assert public.status_code == 200
        assert [model["id"] for model in public.json()["data"]] == ["fake-echo"]

        patched = client.patch(
            f"/v1/admin/keys/{key_id}",
            headers=ADMIN_HEADERS,
            json={
                "label": "renamed",
                "allowed_models": [],
                "rate_limit_per_minute": 9,
                "expires_at": int(time.time()) + 3600,
            },
        )
        assert patched.status_code == 200, patched.text
        assert patched.json()["label"] == "renamed"
        assert patched.json()["allowed_models"] == []
        assert patched.json()["rate_limit_per_minute"] == 9
        assert patched.json()["expires_at"] is not None

        rotated = client.post(
            f"/v1/admin/keys/{key_id}/rotate",
            headers=ADMIN_HEADERS,
            json={"grace_seconds": 3600},
        )
        assert rotated.status_code == 200, rotated.text
        rotated_body = rotated.json()
        new_token = rotated_body["key"]
        assert new_token != token
        assert rotated_body["id"] == key_id
        assert rotated_body["status"] == "rotation_grace"
        assert rotated_body["rotation"]["active"] is True
        for value in (token, new_token):
            response = client.get(
                "/v1/models", headers={"Authorization": f"Bearer {value}"}
            )
            assert response.status_code == 200, response.text

        ended = client.post(
            f"/v1/admin/keys/{key_id}/revoke-rotation", headers=ADMIN_HEADERS
        )
        assert ended.status_code == 200
        old = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {token}"}
        )
        assert old.status_code == 401
        current = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {new_token}"}
        )
        assert current.status_code == 200

        revoked = client.post(
            f"/v1/admin/keys/{key_id}/revoke",
            headers=ADMIN_HEADERS,
            json={"reason": "compromised"},
        )
        assert revoked.status_code == 200
        assert revoked.json()["status"] == "revoked"
        assert revoked.json()["revoked_by"] == "admin"
        assert revoked.json()["revocation_reason"] == "compromised"
        rejected = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {new_token}"}
        )
        assert rejected.status_code == 401

        tombstone = client.get(f"/v1/admin/keys/{key_id}", headers=ADMIN_HEADERS)
        assert tombstone.status_code == 200
        assert tombstone.json()["status"] == "revoked"
        edit_revoked = client.patch(
            f"/v1/admin/keys/{key_id}",
            headers=ADMIN_HEADERS,
            json={"label": "nope"},
        )
        assert edit_revoked.status_code == 409
        assert edit_revoked.json()["error"]["code"] == "key_revoked"
        rotate_revoked = client.post(
            f"/v1/admin/keys/{key_id}/rotate", headers=ADMIN_HEADERS
        )
        assert rotate_revoked.status_code == 409

        invalid = client.post(
            "/v1/admin/keys",
            headers=ADMIN_HEADERS,
            json={"label": "bad", "allowed_models": ["missing-model"]},
        )
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "invalid_model"
        missing = client.get("/v1/admin/keys/doesnotexist", headers=ADMIN_HEADERS)
        assert missing.status_code == 404

        ack = client.post(
            "/v1/admin/keys/legacy-notice/ack", headers=ADMIN_HEADERS
        )
        assert ack.status_code == 200
        assert client.get("/v1/admin/keys", headers=ADMIN_HEADERS).json()[
            "legacy_notice"
        ] is None
        audit = client.get("/v1/admin/audit", headers=ADMIN_HEADERS).json()
        actions = {entry["action"] for entry in audit["data"]}
        assert {
            "keys.create",
            "keys.edit",
            "keys.rotate",
            "keys.revoke_rotation",
            "keys.revoke",
            "keys.legacy_notice_ack",
        } <= actions


def test_admin_ui_login_session_csrf_pages_and_key_flow(
    tmp_path: Path, worker_url: str
) -> None:
    app = _app(tmp_path, worker_url)
    with TestClient(app) as client:
        anonymous = client.get("/admin", follow_redirects=False)
        assert anonymous.status_code in {302, 303, 307}
        assert anonymous.headers["location"] == "/admin/login"
        assert anonymous.headers["cache-control"] == "no-store"

        login_page = client.get("/admin/login")
        assert login_page.status_code == 200
        assert "Sign in" in login_page.text
        assert login_page.headers["content-security-policy"].startswith(
            "default-src 'self'"
        )
        assert login_page.headers["x-content-type-options"] == "nosniff"
        assert login_page.headers["x-frame-options"] == "DENY"
        assert login_page.headers["referrer-policy"] == "no-referrer"
        assert login_page.headers["cache-control"] == "no-store"
        assert login_page.headers["pragma"] == "no-cache"
        assert "/admin/catalog" in login_page.text

        for path in (
            "/admin/catalog",
            "/admin/api-reference",
            "/catalog",
            "/api-reference",
        ):
            public_catalog = client.get(path, follow_redirects=False)
            assert public_catalog.status_code == 200, (path, public_catalog.text)
            assert "API Reference" in public_catalog.text
            assert "/v1/admin/models" in public_catalog.text
            assert "Sign in" not in public_catalog.text
            assert public_catalog.headers["content-security-policy"].startswith(
                "default-src 'self'"
            )

        asset = client.get("/admin/static/app.js")
        assert asset.status_code == 200
        assert "default-src 'self'" in asset.headers["content-security-policy"]

        wrong = client.post("/admin/login", data={"key": "wrong-key"})
        assert wrong.status_code == 401
        assert "Invalid admin key" in wrong.text

        login = client.post(
            "/admin/login",
            data={"key": ADMIN_KEY_VALUE},
            follow_redirects=False,
        )
        assert login.status_code in {302, 303}
        assert login.headers["location"] == "/admin"
        set_cookie = login.headers["set-cookie"]
        assert "asr_admin_session=" in set_cookie
        assert "HttpOnly" in set_cookie
        assert "SameSite=lax" in set_cookie.replace("samesite=lax", "SameSite=lax")

        overview = client.get("/admin")
        assert overview.status_code == 200
        assert "Gateway Admin" in overview.text
        assert "Overview" in overview.text
        assert "fake-echo" in overview.text

        for path, marker in [
            ("/admin/models", "Import"),
            ("/admin/keys", "Create API key"),
            ("/admin/jobs", "Jobs"),
            ("/admin/errors", "Errors"),
            ("/admin/audit", "Audit"),
            ("/admin/catalog", "API Reference"),
        ]:
            page = client.get(path)
            assert page.status_code == 200, (path, page.text[:500])
            assert marker in page.text, (path, marker)

        fragment = client.get("/admin/_overview")
        assert fragment.status_code == 200
        assert "fake-echo" in fragment.text

        csrf = _csrf(client.get("/admin/keys").text)
        forbidden = client.post("/admin/keys", data={"label": "no-csrf"})
        assert forbidden.status_code == 403
        assert forbidden.json()["error"]["code"] == "invalid_csrf"

        created = client.post(
            "/admin/keys",
            data={
                "_csrf": csrf,
                "label": "ui-client",
                "rate_limit_per_minute": "12",
                "allowed_models": "fake-echo",
            },
        )
        assert created.status_code == 201, created.text
        token_match = re.search(r"asr_[0-9a-f]{12}_[A-Za-z0-9_-]+", created.text)
        assert token_match is not None
        token = token_match.group(0)
        key_id = token.split("_")[1]
        assert "ui-client" in created.text

        # The plaintext secret is only rendered in the one-time creation response.
        later = client.get("/admin/keys")
        assert token not in later.text
        assert key_id in later.text

        form_page = client.get(f"/admin/keys/{key_id}")
        assert form_page.status_code == 200
        assert "ui-client" in form_page.text

        edited = client.post(
            f"/admin/keys/{key_id}/edit",
            data={
                "_csrf": _csrf(form_page.text),
                "label": "ui-renamed",
                "rate_limit_per_minute": "15",
                "allowed_models": "fake-echo",
            },
            follow_redirects=False,
        )
        assert edited.status_code in {302, 303}
        assert edited.headers["location"] == "/admin/keys"
        assert client.get(f"/admin/keys/{key_id}").text.count("ui-renamed") >= 1

        rotated = client.post(
            f"/admin/keys/{key_id}/rotate",
            data={"_csrf": csrf, "grace_seconds": "3600"},
        )
        assert rotated.status_code == 200
        rotated_tokens = re.findall(
            r"asr_[0-9a-f]{12}_[A-Za-z0-9_-]+", rotated.text
        )
        assert rotated_tokens
        new_token = rotated_tokens[0]
        assert new_token != token

        ended = client.post(
            f"/admin/keys/{key_id}/revoke-rotation",
            data={"_csrf": csrf},
            follow_redirects=False,
        )
        assert ended.status_code in {302, 303}
        assert client.get(
            "/v1/models", headers={"Authorization": f"Bearer {token}"}
        ).status_code == 401

        revoked = client.post(
            f"/admin/keys/{key_id}/revoke",
            data={"_csrf": csrf, "reason": "ui-test"},
            follow_redirects=False,
        )
        assert revoked.status_code in {302, 303}
        assert client.get(
            "/v1/models", headers={"Authorization": f"Bearer {new_token}"}
        ).status_code == 401
        assert "Revoked API key." in client.get("/admin/keys").text

        # Logout requires CSRF and invalidates the session cookie.
        bad_logout = client.post("/admin/logout", data={})
        assert bad_logout.status_code == 403
        logout = client.post(
            "/admin/logout", data={"_csrf": csrf}, follow_redirects=False
        )
        assert logout.status_code in {302, 303}
        assert logout.headers["location"] == "/admin/login"
        after_logout = client.get("/admin", follow_redirects=False)
        assert after_logout.status_code in {302, 303, 307}


def test_admin_ui_logout_all_invalidates_other_sessions(
    tmp_path: Path, worker_url: str
) -> None:
    app = _app(tmp_path, worker_url)
    with TestClient(app) as client:
        client.post("/admin/login", data={"key": ADMIN_KEY_VALUE})
        old_session_id = client.cookies.get("asr_admin_session")
        assert old_session_id is not None
        # Logging in again creates a fresh session without deleting the old one.
        client.post("/admin/login", data={"key": ADMIN_KEY_VALUE})
        new_session_id = client.cookies.get("asr_admin_session")
        assert new_session_id is not None and new_session_id != old_session_id
        page = client.get("/admin/keys")
        assert page.status_code == 200
        csrf = _csrf(page.text)
        logout_all = client.post(
            "/admin/logout-all",
            data={"_csrf": csrf},
            follow_redirects=False,
        )
        assert logout_all.status_code in {302, 303}
        manager = app.state.admin_sessions
        assert manager.get_session(old_session_id) is None
        assert manager.get_session(new_session_id) is None


def test_admin_ui_login_rate_limit_and_secure_cookie(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
    )
    with files.config.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[admin]\n"
            "cookie_secure = true\n"
            "login_max_failures = 2\n"
            "login_window_seconds = 60\n"
        )
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    with TestClient(app) as client:
        for _ in range(2):
            failure = client.post("/admin/login", data={"key": "bad"})
            assert failure.status_code == 401
        limited = client.post("/admin/login", data={"key": ADMIN_KEY_VALUE})
        assert limited.status_code == 429
        assert int(limited.headers["retry-after"]) >= 1
        assert "Too many failed login attempts" in limited.text

        # A trusted proxy IP change (none configured) uses the peer address; clear
        # the limiter by creating a new client against the same app state.
        manager = app.state.admin_sessions
        manager.record_login_success("testclient")
        login = client.post(
            "/admin/login",
            data={"key": ADMIN_KEY_VALUE},
            follow_redirects=False,
        )
        assert login.status_code in {302, 303}
        cookie = login.headers["set-cookie"]
        assert "Secure" in cookie
        assert "HttpOnly" in cookie


def test_admin_ui_disabled_without_admin_key_and_public_docs_disabled(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    with TestClient(app) as client:
        for path in ("/admin", "/admin/login", "/v1/admin/overview"):
            response = client.get(path)
            assert response.status_code == 404, (path, response.text)
        public_catalog = client.get("/admin/catalog")
        assert public_catalog.status_code == 200
        assert "API Reference" in public_catalog.text
        for path in ("/docs", "/redoc", "/openapi.json"):
            assert client.get(path).status_code == 404

    config_text = files.config.read_text(encoding="utf-8").replace(
        "[server]\n", "expose_docs = true\n\n[server]\n", 1
    )
    files.config.write_text(config_text, encoding="utf-8")
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    with TestClient(app) as client:
        assert client.get("/openapi.json").status_code == 200
        assert client.get("/docs").status_code == 200


def test_toml_import_preview_apply_toggle_preservation_and_invalid_block(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
    )
    _two_model_manifest(files, worker_url)
    # Add a third model present only in the initial manifest.
    with files.manifest.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[[models]]\n"
            'id = "removed-model"\n'
            "enabled = false\n"
            'adapter = "fake"\n'
            "gpu_ids = [0]\n"
            "gpu_memory_utilization = 0.1\n"
            "tensor_parallel_size = 1\n"
        )
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    second_path = files.model_path.parent / "second-model"
    new_path = files.model_path.parent / "new-model"
    new_path.mkdir(parents=True, exist_ok=True)
    incoming_toml = (
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = false\n"
        'aliases = ["echo", "updated"]\n'
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        "chunk_max_seconds = 45.0\n"
        'languages = ["en"]\n'
        "capabilities = { segments = true }\n"
        "\n[[models]]\n"
        'id = "second-model"\n'
        "enabled = true\n"
        'aliases = ["second"]\n'
        'adapter = "fake"\n'
        f"path = {json.dumps(str(second_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n'
        "capabilities = { segments = true }\n"
        "\n[[models]]\n"
        'id = "new-model"\n'
        "enabled = false\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(new_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.1\n"
        "tensor_parallel_size = 1\n"
    )
    with TestClient(app) as client:
        preview = client.post(
            "/v1/admin/models/import/preview",
            headers=ADMIN_HEADERS,
            json={"toml": incoming_toml},
        )
        assert preview.status_code == 200, preview.text
        preview_body = preview.json()
        assert preview_body["valid"] is True
        changes = preview_body["changes"]
        assert changes["added"] == ["new-model"]
        assert changes["removed_from_toml"] == ["removed-model"]
        assert changes["unchanged"] == ["second-model"]
        updated = {item["id"]: item for item in changes["updated"]}
        assert set(updated["fake-echo"]["fields"]) >= {
            "aliases",
            "chunk_max_seconds",
        }
        # UI toggles are preserved by default: fake-echo stays enabled even
        # though the incoming TOML sets enabled = false.
        fake_view = next(
            model for model in preview_body["models"] if model["id"] == "fake-echo"
        )
        assert fake_view["enabled"] is True
        second_view = next(
            model for model in preview_body["models"] if model["id"] == "second-model"
        )
        assert second_view["enabled"] is False

        applied = client.post(
            "/v1/admin/models/import/apply",
            headers=ADMIN_HEADERS,
            json={"toml": incoming_toml},
        )
        assert applied.status_code == 200, applied.text
        applied_body = applied.json()
        assert applied_body["generation"] == 1
        assert {model["id"] for model in applied_body["models"]} == {
            "fake-echo",
            "second-model",
            "new-model",
            "removed-model",
        }
        catalog = client.get("/v1/admin/models/catalog", headers=ADMIN_HEADERS)
        models = {model["id"]: model for model in catalog.json()["data"]}
        assert models["fake-echo"]["enabled"] is True
        assert models["fake-echo"]["aliases"] == ["echo", "updated"]
        assert models["fake-echo"]["chunk_max_seconds"] == 45.0
        assert models["second-model"]["enabled"] is False
        assert models["new-model"]["enabled"] is False
        assert models["removed-model"]["in_toml"] is False
        assert models["removed-model"]["not_in_toml"] is True

        # Applying with apply_toggles=true honors the incoming enabled flag.
        toggled = client.post(
            "/v1/admin/models/import/apply",
            headers=ADMIN_HEADERS,
            json={"toml": incoming_toml, "apply_toggles": True},
        )
        assert toggled.status_code == 200, toggled.text
        models = {
            model["id"]: model
            for model in client.get(
                "/v1/admin/models/catalog", headers=ADMIN_HEADERS
            ).json()["data"]
        }
        assert models["fake-echo"]["enabled"] is False
        assert models["second-model"]["enabled"] is True

        generation_before_invalid = client.get(
            "/v1/admin/models/catalog", headers=ADMIN_HEADERS
        ).json()["catalog"]["generation"]
        invalid_toml = incoming_toml.replace(
            'id = "new-model"\nenabled = false\nadapter = "fake"',
            'id = "new-model"\nenabled = true\nadapter = "fake"',
        ).replace(str(new_path), str(tmp_path / "missing-snapshot"))
        invalid = client.post(
            "/v1/admin/models/import/apply",
            headers=ADMIN_HEADERS,
            json={"toml": invalid_toml, "apply_toggles": True},
        )
        assert invalid.status_code == 422, invalid.text
        assert invalid.json()["error"]["code"] == "invalid_manifest"
        unchanged = client.get(
            "/v1/admin/models/catalog", headers=ADMIN_HEADERS
        ).json()
        assert unchanged["catalog"]["generation"] == generation_before_invalid
        assert {
            model["id"]: model for model in unchanged["data"]
        }["fake-echo"]["enabled"] is False

        bad_toml = client.post(
            "/v1/admin/models/import/preview",
            headers=ADMIN_HEADERS,
            json={"toml": "not = [valid"},
        )
        assert bad_toml.status_code == 422
        missing_body = client.post(
            "/v1/admin/models/import/preview",
            headers=ADMIN_HEADERS,
            json={},
        )
        assert missing_body.status_code == 422


def test_admin_ui_import_preview_and_model_actions(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
    )
    _two_model_manifest(files, worker_url)
    second_path = files.model_path.parent / "second-model"
    incoming_toml = (
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n'
        "capabilities = { segments = true }\n"
        "\n[[models]]\n"
        'id = "second-model"\n'
        "enabled = false\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(second_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n'
        "capabilities = { segments = true }\n"
    )
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    with TestClient(app) as client:
        client.post("/admin/login", data={"key": ADMIN_KEY_VALUE})
        csrf = _csrf(client.get("/admin/models").text)

        preview = client.post(
            "/admin/models/import/preview",
            data={"_csrf": csrf, "toml": incoming_toml},
        )
        assert preview.status_code == 200, preview.text
        assert "Import preview" in preview.text

        apply_bad = client.post(
            "/admin/models/import/apply",
            data={"_csrf": csrf, "toml": "not valid toml ["},
            follow_redirects=False,
        )
        assert apply_bad.status_code in {302, 303}
        assert "Could not apply manifest" in client.get("/admin/models").text

        applied = client.post(
            "/admin/models/import/apply",
            data={"_csrf": csrf, "toml": incoming_toml},
            follow_redirects=False,
        )
        assert applied.status_code in {302, 303}
        page = client.get("/admin/models")
        assert "Applied manifest import" in page.text
        assert "second-model" in page.text

        enable = client.post(
            "/admin/models/second-model/enable",
            data={"_csrf": csrf},
            follow_redirects=False,
        )
        assert enable.status_code in {302, 303}
        assert "Enabled model second-model." in client.get("/admin/models").text

        disable = client.post(
            "/admin/models/second-model/disable",
            data={"_csrf": csrf},
            follow_redirects=False,
        )
        assert disable.status_code in {302, 303}
        assert (
            "Disabled model second-model after draining active work."
            in client.get("/admin/models").text
        )

        force = client.post(
            "/admin/models/second-model/force-stop",
            data={"_csrf": csrf},
            follow_redirects=False,
        )
        assert force.status_code in {302, 303}
        assert "Force-stopped model second-model" in client.get("/admin/models").text


def test_admin_legacy_notice_and_ui_ack(tmp_path: Path, worker_url: str) -> None:
    app = _app(tmp_path, worker_url)
    with TestClient(app) as client:
        client.post("/admin/login", data={"key": ADMIN_KEY_VALUE})
        overview = client.get("/admin")
        assert overview.status_code == 200
        assert "Legacy API keys imported" in overview.text
        csrf = _csrf(overview.text)
        ack = client.post(
            "/admin/keys/legacy-notice/ack",
            data={"_csrf": csrf},
            follow_redirects=False,
        )
        assert ack.status_code in {302, 303}
        assert "Legacy API keys imported" not in client.get("/admin").text


def test_admin_key_expiry_rejects_public_calls_and_retains_record(
    tmp_path: Path, worker_url: str
) -> None:
    now = [1_700_000_000.0]
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
    )
    app = create_app(
        files.config,
        files.secrets,
        vad_detector=WholeAudioSpeechDetector(),
        clock=lambda: now[0],
    )
    with TestClient(app) as client:
        created = client.post(
            "/v1/admin/keys",
            headers=ADMIN_HEADERS,
            json={"label": "short-lived", "expires_at": now[0] + 60},
        )
        assert created.status_code == 201
        token = created.json()["key"]
        key_id = created.json()["id"]
        assert client.get(
            "/v1/models", headers={"Authorization": f"Bearer {token}"}
        ).status_code == 200

        now[0] += 61
        expired = client.get(
            "/v1/models", headers={"Authorization": f"Bearer {token}"}
        )
        assert expired.status_code == 401
        # A second attempt does not duplicate the expiry audit entry.
        assert client.get(
            "/v1/models", headers={"Authorization": f"Bearer {token}"}
        ).status_code == 401
        record = client.get(f"/v1/admin/keys/{key_id}", headers=ADMIN_HEADERS)
        assert record.status_code == 200
        assert record.json()["status"] == "expired"
        audit = client.get("/v1/admin/audit?action=keys.expired", headers=ADMIN_HEADERS)
        assert audit.json()["total"] == 1

        # The expired key remains listed and can be edited, but not revived
        # by rotating because expiry is independent of secret rotation.
        listing = client.get("/v1/admin/keys", headers=ADMIN_HEADERS)
        assert any(item["id"] == key_id for item in listing.json()["data"])


def test_admin_jobs_filters_cancel_and_delete(tmp_path: Path, worker_url: str) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
        api_keys=[
            {
                "label": "jobs",
                "key": "sk-jobs-key",
                "rate_limit_per_minute": 100_000,
            }
        ],
    )
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    headers = {"Authorization": "Bearer sk-jobs-key"}
    with TestClient(app) as client:
        block_fake_worker(worker_url, enabled=True)
        try:
            created = client.post(
                "/v1/jobs",
                headers=headers,
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo"},
            )
            assert created.status_code == 202, created.text
            job_id = created.json()["id"]

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                job = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
                if job["status"] == "running":
                    break
                time.sleep(0.01)
            assert job["status"] == "running"

            listing = client.get(
                "/v1/admin/jobs?owner=jobs&status=running&model=fake-echo",
                headers=ADMIN_HEADERS,
            )
            assert listing.status_code == 200, listing.text
            body = listing.json()
            assert body["total"] == 1
            entry = body["data"][0]
            assert entry["id"] == job_id
            assert entry["owner"] == "jobs"
            assert "result" not in entry
            assert body["summary"]["running"] == 1

            invalid = client.get(
                "/v1/admin/jobs?status=bogus", headers=ADMIN_HEADERS
            )
            assert invalid.status_code == 422
            mismatch = client.get(
                "/v1/admin/jobs?owner=a&api_key_label=b", headers=ADMIN_HEADERS
            )
            assert mismatch.status_code == 422

            cancelled = client.post(
                f"/v1/admin/jobs/{job_id}/cancel", headers=ADMIN_HEADERS
            )
            assert cancelled.status_code == 200, cancelled.text
            assert cancelled.json()["status"] == "cancelled"

            deleted = client.delete(
                f"/v1/admin/jobs/{job_id}", headers=ADMIN_HEADERS
            )
            assert deleted.status_code == 204
            assert (
                client.delete(
                    f"/v1/admin/jobs/{job_id}", headers=ADMIN_HEADERS
                ).status_code
                == 404
            )

            # A completed job can still be deleted after success.
            release_fake_worker(worker_url, count=1)
            block_fake_worker(worker_url, enabled=False)
            created = client.post(
                "/v1/jobs",
                headers=headers,
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo"},
            )
            assert created.status_code == 202
            second_id = created.json()["id"]
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                job = client.get(f"/v1/jobs/{second_id}", headers=headers).json()
                if job["status"] in {"succeeded", "failed"}:
                    break
                time.sleep(0.01)
            assert job["status"] == "succeeded"
            admin_entry = client.get(
                "/v1/admin/jobs?status=succeeded", headers=ADMIN_HEADERS
            ).json()["data"]
            assert admin_entry[0]["result_summary"]["text_length"] > 0
            assert (
                client.delete(
                    f"/v1/admin/jobs/{second_id}", headers=ADMIN_HEADERS
                ).status_code
                == 204
            )

            errors = client.get("/v1/admin/errors", headers=ADMIN_HEADERS)
            assert errors.status_code == 200
            assert errors.json()["object"] == "list"
        finally:
            block_fake_worker(worker_url, enabled=False)
            release_fake_worker(worker_url, count=10)


def test_revoking_key_can_cancel_jobs_or_drain_existing_jobs(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
    )
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    with TestClient(app) as client:
        created = client.post(
            "/v1/admin/keys", headers=ADMIN_HEADERS, json={"label": "worker-key"}
        )
        key_id = created.json()["id"]
        token = created.json()["key"]
        headers = {"Authorization": f"Bearer {token}"}

        block_fake_worker(worker_url, enabled=True)
        try:
            first = client.post(
                "/v1/jobs",
                headers=headers,
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo"},
            )
            assert first.status_code == 202
            first_id = first.json()["id"]
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                status = client.get(
                    "/v1/admin/jobs", headers=ADMIN_HEADERS
                ).json()["data"][0]["status"]
                if status == "running":
                    break
                time.sleep(0.01)
            assert status == "running"

            # A second job queues behind the first (worker concurrency is 1).
            second = client.post(
                "/v1/jobs",
                headers=headers,
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo"},
            )
            assert second.status_code == 202
            second_id = second.json()["id"]

            revoked = client.post(
                f"/v1/admin/keys/{key_id}/revoke",
                headers=ADMIN_HEADERS,
                json={"cancel_jobs": True, "reason": "offboarded"},
            )
            assert revoked.status_code == 200, revoked.text
            assert revoked.json()["cancelled_jobs"] == 2
            # New calls are rejected immediately after revocation.
            assert client.get("/v1/models", headers=headers).status_code == 401
            # Accepted jobs remain admin-visible.
            listed = client.get(
                "/v1/admin/jobs?status=cancelled", headers=ADMIN_HEADERS
            ).json()
            ids = {entry["id"] for entry in listed["data"]}
            assert {first_id, second_id} <= ids

            # Default revocation drains existing work instead of cancelling it.
            release_fake_worker(worker_url, count=10)
            block_fake_worker(worker_url, enabled=False)
            second_key = client.post(
                "/v1/admin/keys", headers=ADMIN_HEADERS, json={"label": "drain-key"}
            )
            drain_id = second_key.json()["id"]
            drain_token = second_key.json()["key"]
            drain_headers = {"Authorization": f"Bearer {drain_token}"}
            accepted = client.post(
                "/v1/jobs",
                headers=drain_headers,
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo"},
            )
            assert accepted.status_code == 202
            drain_job = accepted.json()["id"]
            revoked_drain = client.post(
                f"/v1/admin/keys/{drain_id}/revoke",
                headers=ADMIN_HEADERS,
                json={},
            )
            assert revoked_drain.status_code == 200
            assert revoked_drain.json()["cancelled_jobs"] == 0
            assert client.get("/v1/models", headers=drain_headers).status_code == 401
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                entry = next(
                    item
                    for item in client.get(
                        "/v1/admin/jobs?limit=100", headers=ADMIN_HEADERS
                    ).json()["data"]
                    if item["id"] == drain_job
                )
                if entry["status"] in {"succeeded", "failed", "cancelled"}:
                    break
                time.sleep(0.01)
            assert entry["status"] == "succeeded"
        finally:
            block_fake_worker(worker_url, enabled=False)
            release_fake_worker(worker_url, count=10)


def test_admin_force_stop_cancels_active_and_queued_jobs(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
    )
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    headers = {"Authorization": "Bearer sk-test-key"}
    with TestClient(app) as client:
        block_fake_worker(worker_url, enabled=True)
        try:
            first = client.post(
                "/v1/jobs",
                headers=headers,
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo"},
            )
            assert first.status_code == 202, first.text
            first_id = first.json()["id"]
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                record = client.get(
                    "/v1/admin/jobs?status=running", headers=ADMIN_HEADERS
                ).json()["data"]
                if record:
                    break
                time.sleep(0.01)
            assert record and record[0]["id"] == first_id

            second = client.post(
                "/v1/jobs",
                headers=headers,
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo"},
            )
            assert second.status_code == 202, second.text
            second_id = second.json()["id"]

            forced = client.post(
                "/v1/admin/models/fake-echo/force-stop",
                headers=ADMIN_HEADERS,
            )
            assert forced.status_code == 200, forced.text
            assert forced.json()["enabled"] is False
            assert forced.json()["cancelled_jobs"] == 2

            listed = client.get(
                "/v1/admin/jobs?status=cancelled", headers=ADMIN_HEADERS
            ).json()["data"]
            assert {entry["id"] for entry in listed} == {first_id, second_id}
            # New submissions are rejected while the model is disabled.
            rejected = client.post(
                "/v1/jobs",
                headers=headers,
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo"},
            )
            assert rejected.status_code in {400, 404, 409, 422}
        finally:
            block_fake_worker(worker_url, enabled=False)
            release_fake_worker(worker_url, count=10)


def test_admin_ui_jobs_cancel_and_delete_flow(tmp_path: Path, worker_url: str) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY_VALUE,
    )
    app = create_app(
        files.config, files.secrets, vad_detector=WholeAudioSpeechDetector()
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    with TestClient(app) as client:
        block_fake_worker(worker_url, enabled=True)
        try:
            created = client.post(
                "/v1/jobs",
                headers={"Authorization": "Bearer sk-test-key"},
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
                data={"model": "fake-echo"},
            )
            job_id = created.json()["id"]
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                record = client.get(
                    f"/v1/jobs/{job_id}",
                    headers={"Authorization": "Bearer sk-test-key"},
                ).json()
                if record["status"] == "running":
                    break
                time.sleep(0.01)
            assert record["status"] == "running"
            client.post("/admin/login", data={"key": ADMIN_KEY_VALUE})
            page = client.get("/admin/jobs?status=running&model=fake-echo")
            assert page.status_code == 200
            assert job_id in page.text
            csrf = _csrf(page.text)

            cancelled = client.post(
                f"/admin/jobs/{job_id}/cancel",
                data={"_csrf": csrf},
                follow_redirects=False,
            )
            assert cancelled.status_code in {302, 303}
            cancelled_page = client.get("/admin/jobs?status=cancelled")
            assert f"Cancelled job {job_id}." in cancelled_page.text
            assert "fake-echo" in cancelled_page.text

            deleted = client.post(
                f"/admin/jobs/{job_id}/delete",
                data={"_csrf": csrf},
                follow_redirects=False,
            )
            assert deleted.status_code in {302, 303}
            after = client.get("/admin/jobs")
            assert f"Deleted job {job_id}." in after.text
            assert f"<code>{job_id}</code>" not in after.text
        finally:
            block_fake_worker(worker_url, enabled=False)
            release_fake_worker(worker_url, count=10)


def test_admin_api_catalog_and_key_delete_alias(
    tmp_path: Path, worker_url: str
) -> None:
    app = _app(tmp_path, worker_url)
    with TestClient(app) as client:
        catalog = client.get("/v1/admin/catalog", headers=ADMIN_HEADERS)
        assert catalog.status_code == 200, catalog.text
        body = catalog.json()
        assert body["object"] == "api_catalog"
        assert body["live"]["public_docs_enabled"] is False
        assert body["live"]["api_key_count"] == 2
        assert any(model["id"] == "fake-echo" for model in body["live"]["models"])
        groups = {group["id"]: group for group in body["groups"]}
        assert set(groups) >= {"public", "admin", "ops", "supervisor", "worker"}
        for group in groups.values():
            assert group["endpoints"], group["id"]
        admin_paths = {e["path"] for e in groups["admin"]["endpoints"]}
        assert "/v1/admin/models/{model_id}/enable" in admin_paths
        assert any("/v1/admin/keys" in path for path in admin_paths)
        assert any(e["curl"] for e in groups["public"]["endpoints"])
        assert all(
            "curl" in endpoint for endpoint in groups["admin"]["endpoints"]
        )

        created = client.post(
            "/v1/admin/keys",
            headers=ADMIN_HEADERS,
            json={"label": "to-delete"},
        )
        key_id = created.json()["id"]
        token = created.json()["key"]
        deleted = client.delete(
            f"/v1/admin/keys/{key_id}", headers=ADMIN_HEADERS
        )
        assert deleted.status_code == 200, deleted.text
        assert deleted.json()["status"] == "revoked"
        assert client.get(
            "/v1/models", headers={"Authorization": f"Bearer {token}"}
        ).status_code == 401

        client.post("/admin/login", data={"key": ADMIN_KEY_VALUE})
        ui = client.get("/admin/catalog")
        assert ui.status_code == 200
        assert "API Reference" in ui.text
        assert "/v1/admin/models" in ui.text
