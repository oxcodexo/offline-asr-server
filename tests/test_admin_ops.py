"""Admin API, ops listener, metrics, and structured-log integration tests."""

from __future__ import annotations

import concurrent.futures
import json
import re
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from asr_gateway import create_app
from asr_gateway.app import create_app_from_settings
from asr_gateway.config import Settings, load_settings
from asr_gateway.logging_setup import configure_logging
from asr_gateway.observability import RecentErrorStore
from asr_gateway.ops import create_ops_app
from asr_logging import register_secret
from asr_supervisor.app import create_supervisor_app
from asr_supervisor.health import HttpWorkerHealthProbe
from tests.supervisor_support import (
    FakeDockerClient,
    StaticAddressResolver,
    fake_model_spec,
    serve_app,
    wait_until,
    write_supervisor_files,
)
from tests.support import (
    ADMIN_HEADERS,
    ADMIN_KEY,
    API_HEADERS,
    API_KEY,
    INTERNAL_TOKEN,
    GatewayFiles,
    WholeAudioSpeechDetector,
    control_fake_worker,
    fake_worker_state,
    fetch_job,
    free_port,
    generate_audio,
    post_transcription,
    release_fake_worker,
    submit_job,
    wait_for_job_status,
    write_gateway_files,
)


@dataclass
class LiveStack:
    supervisor_app: FastAPI
    supervisor_url: str
    docker: FakeDockerClient
    gateway_app: FastAPI
    gateway_url: str
    ops_app: FastAPI
    ops_url: str
    settings: Settings
    files: GatewayFiles


def _admin_headers(request_id: str | None = None) -> dict[str, str]:
    headers = dict(ADMIN_HEADERS)
    if request_id is not None:
        headers["X-Request-ID"] = request_id
    return headers


def _default_gateway_kwargs(**overrides: Any) -> dict[str, Any]:
    options: dict[str, Any] = {
        "admin_key": ADMIN_KEY,
        "api_keys": [
            {
                "label": "tests",
                "key": API_KEY,
                "rate_limit_per_minute": 100_000,
            }
        ],
    }
    options.update(overrides)
    return options


def _write_supervised_gateway_files(
    root: Path,
    supervisor_url: str,
    *,
    worker_url: str,
    gateway_kwargs: dict[str, Any] | None = None,
) -> GatewayFiles:
    files = write_gateway_files(
        root,
        worker_url=worker_url,
        **(gateway_kwargs or {}),
    )
    with files.config.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[supervisor]\n"
            f"base_url = {json.dumps(supervisor_url)}\n"
            "request_timeout_seconds = 5\n"
            "health_timeout_seconds = 1\n"
        )
    return files


def _make_supervisor_app(
    root: Path,
    worker_url: str,
    *,
    supervisor_kwargs: dict[str, Any] | None = None,
) -> tuple[FastAPI, FakeDockerClient]:
    options: dict[str, Any] = {
        "health_check_interval_seconds": 60.0,
        "idle_check_interval_seconds": 60.0,
    }
    options.update(supervisor_kwargs or {})
    files = write_supervisor_files(
        root,
        models=[fake_model_spec(root, "fake-echo")],
        **options,
    )
    docker = FakeDockerClient()
    config = files.load()
    app = create_supervisor_app(
        config,
        docker=docker,
        health=HttpWorkerHealthProbe(),
        address_resolver=StaticAddressResolver(worker_url),
    )
    return app, docker


@contextmanager
def live_stack(
    tmp_path: Path,
    worker_url: str,
    *,
    gateway_kwargs: dict[str, Any] | None = None,
    supervisor_kwargs: dict[str, Any] | None = None,
) -> Iterator[LiveStack]:
    with ExitStack() as stack:
        supervisor_app, docker = _make_supervisor_app(
            tmp_path / "supervisor",
            worker_url,
            supervisor_kwargs=supervisor_kwargs,
        )
        supervisor_url = stack.enter_context(serve_app(supervisor_app))
        files = _write_supervised_gateway_files(
            tmp_path / "gateway",
            supervisor_url,
            worker_url=worker_url,
            gateway_kwargs=gateway_kwargs or _default_gateway_kwargs(),
        )
        settings = load_settings(files.config, files.secrets)
        gateway_app = create_app_from_settings(
            settings, vad_detector=WholeAudioSpeechDetector()
        )
        gateway_url = stack.enter_context(serve_app(gateway_app))
        ops_app = create_ops_app(settings, gateway_app.state.worker_router)
        ops_url = stack.enter_context(serve_app(ops_app))
        yield LiveStack(
            supervisor_app=supervisor_app,
            supervisor_url=supervisor_url,
            docker=docker,
            gateway_app=gateway_app,
            gateway_url=gateway_url,
            ops_app=ops_app,
            ops_url=ops_url,
            settings=settings,
            files=files,
        )


def _submit_job_with_key(
    base_url: str,
    audio: Path,
    key: str,
    *,
    model_id: str = "fake-echo",
    request_id: str | None = None,
) -> httpx.Response:
    headers = {"Authorization": f"Bearer {key}"}
    if request_id is not None:
        headers["X-Request-ID"] = request_id
    return httpx.post(
        f"{base_url}/v1/jobs",
        headers=headers,
        files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
        data={"model": model_id},
        timeout=10.0,
        trust_env=False,
    )


def _fetch_job_with_key(base_url: str, job_id: str, key: str) -> dict[str, Any]:
    response = httpx.get(
        f"{base_url}/v1/jobs/{job_id}",
        headers={"Authorization": f"Bearer {key}"},
        timeout=5.0,
        trust_env=False,
    )
    assert response.status_code == 200, response.text
    return cast(dict[str, Any], response.json())


def _wait_job_status(
    base_url: str, job_id: str, key: str, status: str, *, timeout: float = 5.0
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = _fetch_job_with_key(base_url, job_id, key)
        if last["status"] == status:
            return last
        if last["status"] in {"succeeded", "failed", "cancelled"}:
            raise AssertionError(
                f"job reached {last['status']!r} while waiting for {status!r}: {last}"
            )
        time.sleep(0.01)
    raise AssertionError(f"job did not reach {status!r}; last state: {last}")


def _admin_models(stack: LiveStack) -> dict[str, Any]:
    response = httpx.get(
        f"{stack.gateway_url}/v1/admin/models",
        headers=ADMIN_HEADERS,
        timeout=5.0,
        trust_env=False,
    )
    assert response.status_code == 200, response.text
    return cast(dict[str, Any], response.json())


def _model_state(stack: LiveStack, model_id: str = "fake-echo") -> dict[str, Any]:
    response = httpx.get(
        f"{stack.gateway_url}/v1/admin/models/{model_id}",
        headers=ADMIN_HEADERS,
        timeout=5.0,
        trust_env=False,
    )
    assert response.status_code == 200, response.text
    return cast(dict[str, Any], response.json())


def _metric_value(
    body: str, metric_name: str, labels: dict[str, str] | None = None
) -> float:
    expected = labels or {}
    for line in body.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        selector, _, raw_value = stripped.rpartition(" ")
        if selector == metric_name:
            if not expected:
                return float(raw_value)
            continue
        if not selector.startswith(metric_name + "{"):
            continue
        parsed = dict(re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"', selector))
        if parsed == expected:
            return float(raw_value)
    raise AssertionError(f"metric {metric_name} with labels {expected} not found")


def test_admin_routes_disabled_without_key_and_not_on_public_listener(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = create_app(
        files.config,
        files.secrets,
        vad_detector=WholeAudioSpeechDetector(),
    )

    with TestClient(app) as client:
        for path in (
            "/v1/admin/models",
            "/v1/admin/workers",
            "/v1/admin/state",
            "/v1/admin/models/fake-echo/preload",
            "/v1/admin/jobs",
            "/v1/admin/errors",
        ):
            method = "POST" if path.endswith(("/preload", "/unload")) else "GET"
            for headers in ({}, API_HEADERS, ADMIN_HEADERS):
                response = client.request(method, path, headers=headers)
                assert response.status_code == 404, (path, headers, response.text)
        for path in ("/healthz", "/readyz", "/metrics"):
            assert client.get(path).status_code == 404


def test_admin_auth_gating_and_admin_key_never_logged(
    tmp_path: Path,
    worker_url: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    files = write_gateway_files(
        tmp_path, worker_url=worker_url, admin_key=ADMIN_KEY
    )
    app = create_app(
        files.config,
        files.secrets,
        vad_detector=WholeAudioSpeechDetector(),
    )
    wrong_key = "wrong-admin-key-never-log"

    with TestClient(app) as client:
        missing = client.get("/v1/admin/models")
        assert missing.status_code == 401
        assert missing.json()["error"]["code"] == "invalid_admin_key"
        assert missing.headers["www-authenticate"] == "Bearer"

        malformed = client.get(
            "/v1/admin/models", headers={"Authorization": "Basic not-bearer"}
        )
        assert malformed.status_code == 401
        assert malformed.json()["error"]["code"] == "invalid_admin_key"

        wrong = client.get(
            "/v1/admin/models",
            headers={"Authorization": f"Bearer {wrong_key}"},
        )
        assert wrong.status_code == 401
        assert wrong.json()["error"]["code"] == "invalid_admin_key"

        regular = client.get("/v1/admin/models", headers=API_HEADERS)
        assert regular.status_code == 403
        assert regular.json()["error"]["code"] == "admin_required"

        allowed = client.get(
            "/v1/admin/models",
            headers={**ADMIN_HEADERS, "X-Request-ID": "admin-auth-ok"},
        )
        assert allowed.status_code == 200, allowed.text
        assert allowed.headers["x-request-id"] == "admin-auth-ok"
        assert [item["model_id"] for item in allowed.json()["data"]] == ["fake-echo"]

    output = capsys.readouterr().out
    assert ADMIN_KEY not in output
    assert API_KEY not in output
    assert wrong_key not in output
    assert INTERNAL_TOKEN not in output
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    completed = [record for record in records if record.get("event") == "request.completed"]
    admin_record = next(
        record for record in completed if record.get("request_id") == "admin-auth-ok"
    )
    assert admin_record["component"] == "gateway"
    assert admin_record["api_key_label"] == "admin"
    assert admin_record["status_code"] == 200
    assert any(
        record.get("status_code") == 403
        and record.get("error_code") == "admin_required"
        for record in completed
    )
    assert any(
        record.get("status_code") == 401
        and record.get("error_code") == "invalid_admin_key"
        for record in completed
    )


def test_recent_error_store_is_bounded_and_redacts_secrets() -> None:
    secret = "recent-error-secret-value-123"
    register_secret(secret)
    store = RecentErrorStore(max_entries=3, clock=lambda: 1_700_000_000.0)

    for index in range(5):
        store.add(
            code=f"code-{index}",
            message=f"failure {index} {secret} " + "x" * 2000,
            model_id="fake-echo",
            job_id=f"job-{index}",
            request_id=f"req-{index}",
        )

    entries = store.snapshot()
    assert len(entries) == 3
    assert [entry["code"] for entry in entries] == ["code-4", "code-3", "code-2"]
    assert all(
        set(entry)
        >= {
            "code",
            "message",
            "model",
            "model_id",
            "job_id",
            "request_id",
            "timestamp",
        }
        for entry in entries
    )
    assert all(secret not in entry["message"] for entry in entries)
    assert "[REDACTED]" in entries[0]["message"]
    assert len(entries[0]["message"]) <= 1024 + 3
    assert entries[0]["timestamp"].startswith("2023-11-14T22:13:20")


def test_admin_state_queue_depth_and_idempotent_preload_unload_actions(
    tmp_path: Path, worker_url: str
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    with live_stack(
        tmp_path,
        worker_url,
        gateway_kwargs=_default_gateway_kwargs(),
    ) as stack:
        listing = httpx.get(
            f"{stack.gateway_url}/v1/admin/models",
            headers=_admin_headers("admin-state-initial"),
            timeout=5.0,
            trust_env=False,
        )
        assert listing.status_code == 200, listing.text
        body = listing.json()
        assert body["supervisor"] == {"available": True, "error": None}
        assert body["total"] == 1
        entry = body["data"][0]
        assert entry["model_id"] == "fake-echo"
        assert entry["model"] == "fake-echo"
        assert entry["state"] == "stopped"
        assert entry["worker_available"] is True
        assert entry["queue_depth"] == {"sync": 0, "async": 0, "async_jobs": 0}
        assert entry["queued_sync"] == 0
        assert entry["queued_async_chunks"] == 0
        assert entry["queued_async_jobs"] == 0
        assert entry["in_flight"] == 0
        assert entry["in_flight_sync"] == 0
        assert entry["in_flight_async"] == 0
        assert entry["worker_concurrency"] == 1
        assert entry["max_queued_jobs"] == 100

        for path in (
            "/v1/admin/models",
            "/v1/admin/workers",
            "/v1/admin/state",
            "/v1/admin/models/fake-echo",
            "/v1/admin/workers/fake-echo",
        ):
            response = httpx.get(
                f"{stack.gateway_url}{path}",
                headers=ADMIN_HEADERS,
                timeout=5.0,
                trust_env=False,
            )
            assert response.status_code == 200, (path, response.text)

        first_preload = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/preload",
            headers=_admin_headers("admin-preload-1"),
            timeout=10.0,
            trust_env=False,
        )
        assert first_preload.status_code == 200, first_preload.text
        preloaded = first_preload.json()
        assert preloaded["state"] == "running"
        assert preloaded["model_id"] == "fake-echo"
        assert preloaded["worker_id"] == "asr-test-stack-fake-echo"
        assert preloaded["container_id"]
        assert len(stack.docker.specs_for_model("fake-echo")) == 1

        second_preload = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/preload",
            headers=_admin_headers("admin-preload-2"),
            timeout=10.0,
            trust_env=False,
        )
        assert second_preload.status_code == 200
        assert second_preload.json()["state"] == "running"
        assert second_preload.json()["container_id"] == preloaded["container_id"]
        assert len(stack.docker.specs_for_model("fake-echo")) == 1

        # Exercise queue depth while one request is in flight and a second is queued.
        control_fake_worker(worker_url, block_all=True)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                first_request = pool.submit(
                    post_transcription,
                    stack.gateway_url,
                    audio,
                    request_id="queue-state-request-1",
                )
                wait_until(
                    lambda: (
                        fake_worker_state(worker_url)["in_flight"] == 1
                        and fake_worker_state(worker_url)["blocked_count"] == 1
                    ),
                    timeout=5.0,
                    message="first synchronous request did not block in worker",
                )
                second_request = pool.submit(
                    post_transcription,
                    stack.gateway_url,
                    audio,
                    request_id="queue-state-request-2",
                )

                def queued_state() -> dict[str, Any]:
                    return _model_state(stack)

                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline:
                    state = queued_state()
                    if state["queued_sync"] >= 1:
                        break
                    time.sleep(0.01)
                else:
                    raise AssertionError("second synchronous request was not queued")

                assert state["state"] == "running"
                assert state["in_flight"] == 1
                assert state["in_flight_sync"] == 1
                assert state["queue_depth"]["sync"] == 1
                assert state["active_leases"] == 1
                control_fake_worker(worker_url, block_all=False)
                release_fake_worker(worker_url)
                assert first_request.result(timeout=10.0).status_code == 200
                assert second_request.result(timeout=10.0).status_code == 200
        finally:
            control_fake_worker(worker_url, block_all=False)
            release_fake_worker(worker_url)

        idle_state = _model_state(stack)
        assert idle_state["state"] == "running"
        assert idle_state["in_flight"] == 0
        assert idle_state["queue_depth"]["sync"] == 0
        assert idle_state["active_leases"] == 0

        first_unload = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/unload",
            headers=_admin_headers("admin-unload-1"),
            timeout=10.0,
            trust_env=False,
        )
        assert first_unload.status_code == 200, first_unload.text
        assert first_unload.json()["state"] == "stopped"
        assert first_unload.json()["container_id"] is None
        assert stack.docker.containers_for_model("fake-echo") == []

        second_unload = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/unload",
            headers=_admin_headers("admin-unload-2"),
            timeout=10.0,
            trust_env=False,
        )
        assert second_unload.status_code == 200
        assert second_unload.json()["state"] == "stopped"
        assert len(stack.docker.specs_for_model("fake-echo")) == 1

        worker_alias_preload = httpx.post(
            f"{stack.gateway_url}/v1/admin/workers/fake-echo/preload",
            headers=ADMIN_HEADERS,
            timeout=10.0,
            trust_env=False,
        )
        assert worker_alias_preload.status_code == 200
        assert worker_alias_preload.json()["state"] == "running"
        worker_alias_unload = httpx.post(
            f"{stack.gateway_url}/v1/admin/workers/fake-echo/unload",
            headers=ADMIN_HEADERS,
            timeout=10.0,
            trust_env=False,
        )
        assert worker_alias_unload.status_code == 200
        assert worker_alias_unload.json()["state"] == "stopped"
        assert len(stack.docker.specs_for_model("fake-echo")) == 2
        assert stack.docker.containers_for_model("fake-echo") == []

        missing = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/missing-model/preload",
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        )
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "model_not_found"


def test_admin_preload_reports_startup_failure_and_unhealthy_state(
    tmp_path: Path, worker_url: str
) -> None:
    control_fake_worker(worker_url, health_failing=True)
    try:
        with live_stack(
            tmp_path,
            worker_url,
            gateway_kwargs=_default_gateway_kwargs(),
            supervisor_kwargs={
                "startup_timeout_seconds": 0.08,
                "health_poll_interval_seconds": 0.01,
                "request_timeout_seconds": 0.05,
            },
        ) as stack:
            failed = httpx.post(
                f"{stack.gateway_url}/v1/admin/models/fake-echo/preload",
                headers=_admin_headers("admin-preload-fail"),
                timeout=10.0,
                trust_env=False,
            )
            assert failed.status_code == 503, failed.text
            assert failed.headers["retry-after"] == "5"
            error = failed.json()["error"]
            assert error["code"] == "worker_startup_timeout"
            assert "fake-echo" in error["message"]

            unhealthy = _model_state(stack)
            assert unhealthy["state"] == "unhealthy"
            assert unhealthy["last_error"]
            assert "did not become healthy" in unhealthy["last_error"]
            assert stack.docker.containers_for_model("fake-echo") == []

            control_fake_worker(
                worker_url, health_failing=False, health_fail_count=0
            )
            recovered = httpx.post(
                f"{stack.gateway_url}/v1/admin/models/fake-echo/preload",
                headers=_admin_headers("admin-preload-recover"),
                timeout=10.0,
                trust_env=False,
            )
            assert recovered.status_code == 200, recovered.text
            assert recovered.json()["state"] == "running"
    finally:
        control_fake_worker(worker_url, health_failing=False, health_fail_count=0)


def test_admin_preload_returns_503_when_supervisor_is_unavailable(
    tmp_path: Path,
) -> None:
    dead_url = f"http://127.0.0.1:{free_port()}"
    files = _write_supervised_gateway_files(
        tmp_path,
        dead_url,
        worker_url=dead_url,
        gateway_kwargs=_default_gateway_kwargs(),
    )
    settings = load_settings(files.config, files.secrets)
    app = create_app_from_settings(
        settings, vad_detector=WholeAudioSpeechDetector()
    )
    ops = create_ops_app(settings, app.state.worker_router)

    with TestClient(app) as client, TestClient(ops) as ops_client:
        preload = client.post(
            "/v1/admin/models/fake-echo/preload", headers=ADMIN_HEADERS
        )
        assert preload.status_code == 503
        assert preload.headers["retry-after"] == "5"
        assert preload.json()["error"]["code"] == "worker_unavailable"
        assert "supervisor is unavailable" in preload.json()["error"]["message"]

        unload = client.post(
            "/v1/admin/models/fake-echo/unload", headers=ADMIN_HEADERS
        )
        assert unload.status_code == 503
        assert unload.json()["error"]["code"] == "worker_unavailable"

        listing = client.get("/v1/admin/models", headers=ADMIN_HEADERS)
        assert listing.status_code == 200
        body = listing.json()
        assert body["supervisor"]["available"] is False
        assert "supervisor" in body["supervisor"]["error"]
        assert body["data"][0]["state"] == "unhealthy"
        assert INTERNAL_TOKEN not in listing.text
        assert ADMIN_KEY not in listing.text

        ready = ops_client.get("/readyz")
        assert ready.status_code == 503
        assert ready.json()["status"] == "degraded"
        assert "supervisor" in ready.json()["checks"]["control_plane"]
        assert ops_client.get("/healthz").status_code == 200


def test_admin_unload_waits_for_inflight_lease_before_removing_container(
    tmp_path: Path, worker_url: str
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    with live_stack(
        tmp_path,
        worker_url,
        gateway_kwargs=_default_gateway_kwargs(),
    ) as stack:
        preloaded = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/preload",
            headers=ADMIN_HEADERS,
            timeout=10.0,
            trust_env=False,
        )
        assert preloaded.status_code == 200
        container_id = preloaded.json()["container_id"]

        control_fake_worker(worker_url, block_all=True)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                request_future = pool.submit(
                    post_transcription,
                    stack.gateway_url,
                    audio,
                    request_id="busy-unload-request",
                )
                wait_until(
                    lambda: (
                        fake_worker_state(worker_url)["in_flight"] == 1
                        and fake_worker_state(worker_url)["blocked_count"] == 1
                    ),
                    timeout=5.0,
                    message="request did not block in worker",
                )

                metrics_body = httpx.get(
                    f"{stack.ops_url}/metrics", timeout=5.0, trust_env=False
                ).text
                assert (
                    _metric_value(
                        metrics_body,
                        "asr_in_flight",
                        {"model": "fake-echo", "class": "sync"},
                    )
                    == 1
                )

                unload_future = pool.submit(
                    httpx.post,
                    f"{stack.gateway_url}/v1/admin/models/fake-echo/unload",
                    headers=_admin_headers("busy-unload-admin"),
                    timeout=10.0,
                    trust_env=False,
                )
                wait_until(
                    lambda: stack.supervisor_app.state.manager.status(
                        "fake-echo"
                    ).state
                    == "stopping",
                    timeout=5.0,
                    message="unload did not enter stopping state",
                )
                stopping = _model_state(stack)
                assert stopping["state"] == "stopping"
                assert stopping["active_leases"] == 1
                assert stopping["container_id"] == container_id
                time.sleep(0.05)
                assert not unload_future.done()
                assert len(stack.docker.containers_for_model("fake-echo")) == 1

                control_fake_worker(worker_url, block_all=False)
                release_fake_worker(worker_url)
                request_response = request_future.result(timeout=10.0)
                assert request_response.status_code == 200, request_response.text
                unload_response = unload_future.result(timeout=10.0)
                assert unload_response.status_code == 200, unload_response.text
                assert unload_response.json()["state"] == "stopped"
                assert stack.docker.containers_for_model("fake-echo") == []
        finally:
            control_fake_worker(worker_url, block_all=False)
            release_fake_worker(worker_url)


def test_admin_jobs_all_keys_pagination_filters_summaries_and_recent_errors(
    tmp_path: Path, worker_url: str
) -> None:
    alpha_key = "sk-alpha-test-key"
    beta_key = "sk-beta-test-key"
    gateway_kwargs = _default_gateway_kwargs(
        api_keys=[
            {
                "label": "alpha",
                "key": alpha_key,
                "rate_limit_per_minute": 100_000,
            },
            {
                "label": "beta",
                "key": beta_key,
                "rate_limit_per_minute": 100_000,
            },
        ]
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with live_stack(
        tmp_path,
        worker_url,
        gateway_kwargs=gateway_kwargs,
    ) as stack:
        alpha_job = _submit_job_with_key(stack.gateway_url, audio, alpha_key)
        assert alpha_job.status_code == 202, alpha_job.text
        alpha_id = alpha_job.json()["id"]
        _wait_job_status(stack.gateway_url, alpha_id, alpha_key, "succeeded")

        control_fake_worker(
            worker_url,
            fail_next=1,
            failure_status=422,
            failure_message=f"bad audio {INTERNAL_TOKEN}",
        )
        try:
            beta_job = _submit_job_with_key(
                stack.gateway_url,
                audio,
                beta_key,
                request_id="beta-job-origin-request",
            )
            assert beta_job.status_code == 202, beta_job.text
            beta_id = beta_job.json()["id"]
            failed_job = _wait_job_status(
                stack.gateway_url, beta_id, beta_key, "failed"
            )
        finally:
            control_fake_worker(
                worker_url,
                fail_next=0,
                failure_status=500,
                failure_message="fake worker injected failure",
            )

        assert failed_job["error"]["code"] == "invalid_request"
        assert "[REDACTED]" in failed_job["error"]["message"]

        listing = httpx.get(
            f"{stack.gateway_url}/v1/admin/jobs",
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        )
        assert listing.status_code == 200, listing.text
        body = listing.json()
        assert body["object"] == "list"
        assert body["total"] == 2
        assert body["limit"] == 20
        assert body["offset"] == 0
        assert body["has_more"] is False
        assert body["summary"]["total"] == 2
        assert body["summary"]["succeeded"] == 1
        assert body["summary"]["failed"] == 1
        assert body["summary"]["by_status"]["succeeded"] == 1
        assert body["summary"]["by_status"]["failed"] == 1
        by_id = {item["id"]: item for item in body["data"]}
        assert set(by_id) == {alpha_id, beta_id}

        alpha_item = by_id[alpha_id]
        assert alpha_item["owner"] == "alpha"
        assert "result" not in alpha_item
        assert alpha_item["result_summary"]["text_length"] > 0
        assert alpha_item["result_summary"]["segment_count"] >= 1
        assert alpha_item["result_summary"]["chunk_count"] >= 1
        assert alpha_item["error_summary"] is None
        assert alpha_item["error"] is None

        beta_item = by_id[beta_id]
        assert beta_item["owner"] == "beta"
        assert "result" not in beta_item
        assert beta_item["result_summary"] is None
        assert beta_item["error_summary"]["code"] == "invalid_request"
        assert beta_item["error_summary"]["message"].startswith("bad audio")
        assert INTERNAL_TOKEN not in listing.text
        assert "fake worker transcribed" not in listing.text
        assert alpha_key not in listing.text
        assert beta_key not in listing.text

        by_owner = httpx.get(
            f"{stack.gateway_url}/v1/admin/jobs",
            params={"owner": "alpha"},
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        ).json()
        assert by_owner["total"] == 1
        assert [item["id"] for item in by_owner["data"]] == [alpha_id]
        assert by_owner["filters"]["owner"] == "alpha"

        by_label = httpx.get(
            f"{stack.gateway_url}/v1/admin/jobs",
            params={"api_key_label": "beta"},
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        ).json()
        assert [item["id"] for item in by_label["data"]] == [beta_id]

        failed_only = httpx.get(
            f"{stack.gateway_url}/v1/admin/jobs",
            params={"status": "failed", "model": "fake-echo"},
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        ).json()
        assert failed_only["total"] == 1
        assert [item["id"] for item in failed_only["data"]] == [beta_id]
        assert failed_only["filters"]["model"] == "fake-echo"

        first_page = httpx.get(
            f"{stack.gateway_url}/v1/admin/jobs",
            params={"limit": 1, "offset": 0},
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        ).json()
        assert len(first_page["data"]) == 1
        assert first_page["total"] == 2
        assert first_page["has_more"] is True
        second_page = httpx.get(
            f"{stack.gateway_url}/v1/admin/jobs",
            params={"limit": 1, "offset": 1},
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        ).json()
        assert len(second_page["data"]) == 1
        assert second_page["has_more"] is False
        assert {first_page["data"][0]["id"], second_page["data"][0]["id"]} == {
            alpha_id,
            beta_id,
        }

        invalid_status = httpx.get(
            f"{stack.gateway_url}/v1/admin/jobs",
            params={"status": "bogus"},
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        )
        assert invalid_status.status_code == 422
        assert invalid_status.json()["error"]["code"] == "invalid_status"

        conflicting_filters = httpx.get(
            f"{stack.gateway_url}/v1/admin/jobs",
            params={"owner": "alpha", "api_key_label": "beta"},
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        )
        assert conflicting_filters.status_code == 422
        assert conflicting_filters.json()["error"]["code"] == "invalid_filter"

        matching_filters = httpx.get(
            f"{stack.gateway_url}/v1/admin/jobs",
            params={"owner": "alpha", "api_key_label": "alpha"},
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        ).json()
        assert matching_filters["total"] == 1
        assert [item["id"] for item in matching_filters["data"]] == [alpha_id]

        bad_auth = httpx.get(
            f"{stack.gateway_url}/v1/models",
            headers={
                "Authorization": "Bearer wrong-api-key",
                "X-Request-ID": "recent-error-request",
            },
            timeout=5.0,
            trust_env=False,
        )
        assert bad_auth.status_code == 401

        errors = httpx.get(
            f"{stack.gateway_url}/v1/admin/errors",
            headers=_admin_headers("recent-errors-query"),
            timeout=5.0,
            trust_env=False,
        )
        assert errors.status_code == 200, errors.text
        error_body = errors.json()
        assert error_body["object"] == "list"
        assert error_body["total"] >= 2
        entries = error_body["data"]
        assert error_body["count"] == len(entries)
        assert error_body["errors"] == entries
        assert all(
            set(entry)
            >= {
                "code",
                "message",
                "model",
                "model_id",
                "job_id",
                "request_id",
                "timestamp",
            }
            for entry in entries
        )
        http_error = next(
            entry for entry in entries if entry["request_id"] == "recent-error-request"
        )
        assert http_error["code"] == "invalid_api_key"
        assert http_error["model_id"] is None
        assert http_error["job_id"] is None
        assert http_error["message"] == "Incorrect API key provided."
        assert datetime.fromisoformat(http_error["timestamp"])

        job_error = next(
            entry for entry in entries if entry["job_id"] == beta_id
        )
        assert job_error["code"] == "invalid_request"
        assert job_error["model_id"] == "fake-echo"
        assert job_error["request_id"] == "beta-job-origin-request"
        assert "[REDACTED]" in job_error["message"]
        assert INTERNAL_TOKEN not in errors.text
        assert "fake worker transcribed" not in errors.text
        assert f"Bearer {alpha_key}" not in errors.text
        assert f"Bearer {beta_key}" not in errors.text

        filtered_errors = httpx.get(
            f"{stack.gateway_url}/v1/admin/errors",
            params={"model": "fake-echo", "limit": 1},
            headers=ADMIN_HEADERS,
            timeout=5.0,
            trust_env=False,
        ).json()
        assert filtered_errors["limit"] == 1
        assert len(filtered_errors["data"]) == 1
        assert filtered_errors["data"][0]["model_id"] == "fake-echo"


def test_ops_metrics_after_traffic_and_readiness_database_failure(
    tmp_path: Path, worker_url: str
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    with live_stack(
        tmp_path,
        worker_url,
        gateway_kwargs=_default_gateway_kwargs(),
    ) as stack:
        sync_response = post_transcription(
            stack.gateway_url,
            audio,
            request_id="metrics-sync-request",
        )
        assert sync_response.status_code == 200, sync_response.text

        not_found = httpx.post(
            f"{stack.gateway_url}/v1/audio/transcriptions",
            headers={**API_HEADERS, "X-Request-ID": "metrics-missing-model"},
            files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
            data={"model": "unknown-model"},
            timeout=10.0,
            trust_env=False,
        )
        assert not_found.status_code == 404

        control_fake_worker(
            worker_url,
            fail_next=1,
            failure_status=500,
            failure_message="temporary worker failure",
        )
        try:
            retry_job = submit_job(stack.gateway_url, audio)
            assert retry_job.status_code == 202, retry_job.text
            retry_id = retry_job.json()["id"]
            retry_result = wait_for_job_status(
                stack.gateway_url, retry_id, "succeeded"
            )
            assert retry_result["status"] == "succeeded"
        finally:
            control_fake_worker(
                worker_url,
                fail_next=0,
                failure_status=500,
                failure_message="fake worker injected failure",
            )

        control_fake_worker(
            worker_url,
            fail_next=1,
            failure_status=422,
            failure_message="permanent worker failure",
        )
        try:
            failed_job = submit_job(stack.gateway_url, audio)
            assert failed_job.status_code == 202, failed_job.text
            failed_id = failed_job.json()["id"]
            assert fetch_job(stack.gateway_url, failed_id)["id"] == failed_id
            failed_result = wait_for_job_status(
                stack.gateway_url, failed_id, "failed"
            )
            assert failed_result["error"]["code"] == "invalid_request"
        finally:
            control_fake_worker(
                worker_url,
                fail_next=0,
                failure_status=500,
                failure_message="fake worker injected failure",
            )

        metrics_response = httpx.get(
            f"{stack.ops_url}/metrics", timeout=5.0, trust_env=False
        )
        assert metrics_response.status_code == 200
        assert metrics_response.headers["content-type"].startswith(
            "text/plain; version=0.0.4"
        )
        metrics_body = metrics_response.text
        assert "# TYPE asr_http_requests_total counter" in metrics_body
        assert "# TYPE asr_http_request_duration_seconds histogram" in metrics_body
        assert (
            _metric_value(
                metrics_body,
                "asr_http_requests_total",
                {
                    "endpoint": "/v1/audio/transcriptions",
                    "model": "fake-echo",
                    "status": "200",
                },
            )
            >= 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_http_request_duration_seconds_count",
                {
                    "endpoint": "/v1/audio/transcriptions",
                    "model": "fake-echo",
                    "status": "200",
                },
            )
            >= 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_http_requests_total",
                {
                    "endpoint": "/v1/audio/transcriptions",
                    "model": "none",
                    "status": "404",
                },
            )
            == 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_worker_cold_starts_total",
                {"model": "fake-echo"},
            )
            == 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_worker_cold_start_duration_seconds_count",
                {"model": "fake-echo"},
            )
            == 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_chunks_processed_total",
                {"model": "fake-echo"},
            )
            == 2
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_chunk_retries_total",
                {"model": "fake-echo"},
            )
            == 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_chunk_failures_total",
                {"model": "fake-echo"},
            )
            == 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_job_failures_total",
                {"model": "fake-echo"},
            )
            == 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_worker_call_failures_total",
                {"model": "fake-echo"},
            )
            >= 2
        )
        for queue_class in ("sync", "async", "async_jobs"):
            assert (
                _metric_value(
                    metrics_body,
                    "asr_queue_depth",
                    {"model": "fake-echo", "class": queue_class},
                )
                == 0
            )
        for in_flight_class in ("sync", "async"):
            assert (
                _metric_value(
                    metrics_body,
                    "asr_in_flight",
                    {"model": "fake-echo", "class": in_flight_class},
                )
                == 0
            )
        assert (
            _metric_value(
                metrics_body,
                "asr_async_jobs",
                {"model": "fake-echo", "state": "queued"},
            )
            == 0
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_job_count",
                {"state": "succeeded"},
            )
            == 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_job_count",
                {"state": "failed"},
            )
            == 1
        )
        for worker_state in (
            "stopped",
            "starting",
            "running",
            "unhealthy",
            "stopping",
        ):
            expected = 1 if worker_state == "running" else 0
            assert (
                _metric_value(
                    metrics_body,
                    "asr_worker_state",
                    {"model": "fake-echo", "state": worker_state},
                )
                == expected
            )
        assert (
            _metric_value(
                metrics_body,
                "asr_scheduler_sync_timeouts_total",
                {"model": "fake-echo"},
            )
            == 0
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_scheduler_queue_rejections_total",
                {"model": "fake-echo"},
            )
            == 0
        )
        for forbidden in (
            API_KEY,
            ADMIN_KEY,
            INTERNAL_TOKEN,
            retry_id,
            failed_id,
            "metrics-sync-request",
        ):
            assert forbidden not in metrics_body

        ready = httpx.get(f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False)
        assert ready.status_code == 200, ready.text
        ready_body = ready.json()
        assert ready_body["status"] == "ok"
        assert ready_body["checks"]["state"] == "ok"
        assert ready_body["checks"]["database"] == "ok"
        assert ready_body["checks"]["control_database"] == "ok"
        assert ready_body["checks"]["catalog_sync"] == "ok"
        assert ready_body["checks"]["control_plane"] == "ok"

        database_path = stack.settings.state_directory / "jobs.sqlite3"
        assert database_path.is_file()
        database_path.unlink()

        degraded = httpx.get(
            f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False
        )
        assert degraded.status_code == 503
        degraded_body = degraded.json()
        assert degraded_body["status"] == "degraded"
        assert degraded_body["checks"]["database"] == "unavailable"
        assert degraded_body["checks"]["state"] == "ok"
        assert degraded_body["checks"]["control_database"] == "ok"
        assert degraded_body["checks"]["catalog_sync"] == "ok"
        still_degraded = httpx.get(
            f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False
        )
        assert still_degraded.status_code == 503
        assert still_degraded.json()["checks"]["database"] == "unavailable"
        live = httpx.get(f"{stack.ops_url}/healthz", timeout=5.0, trust_env=False)
        assert live.status_code == 200
        assert live.json() == {"status": "ok"}


def test_admin_preload_records_cold_start_metrics_once(
    tmp_path: Path, worker_url: str
) -> None:
    with live_stack(
        tmp_path,
        worker_url,
        gateway_kwargs=_default_gateway_kwargs(),
    ) as stack:
        for _ in range(2):
            preload = httpx.post(
                f"{stack.gateway_url}/v1/admin/models/fake-echo/preload",
                headers=ADMIN_HEADERS,
                timeout=10.0,
                trust_env=False,
            )
            assert preload.status_code == 200, preload.text
            assert preload.json()["state"] == "running"

        metrics_body = httpx.get(
            f"{stack.ops_url}/metrics", timeout=5.0, trust_env=False
        ).text
        assert (
            _metric_value(
                metrics_body,
                "asr_worker_cold_starts_total",
                {"model": "fake-echo"},
            )
            == 1
        )
        assert (
            _metric_value(
                metrics_body,
                "asr_worker_cold_start_duration_seconds_count",
                {"model": "fake-echo"},
            )
            == 1
        )

        unload = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/unload",
            headers=ADMIN_HEADERS,
            timeout=10.0,
            trust_env=False,
        )
        assert unload.status_code == 200, unload.text
        assert unload.json()["state"] == "stopped"

        preload_again = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/preload",
            headers=ADMIN_HEADERS,
            timeout=10.0,
            trust_env=False,
        )
        assert preload_again.status_code == 200, preload_again.text
        metrics_body = httpx.get(
            f"{stack.ops_url}/metrics", timeout=5.0, trust_env=False
        ).text
        assert (
            _metric_value(
                metrics_body,
                "asr_worker_cold_starts_total",
                {"model": "fake-echo"},
            )
            == 2
        )


def test_ops_listener_assigns_request_ids_without_polluting_metrics(
    tmp_path: Path,
    worker_url: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    with live_stack(
        tmp_path,
        worker_url,
        gateway_kwargs=_default_gateway_kwargs(),
    ) as stack:
        for path in ("/healthz", "/readyz", "/metrics"):
            response = httpx.get(
                f"{stack.ops_url}{path}", timeout=5.0, trust_env=False
            )
            assert response.status_code == 200, response.text
            assert re.fullmatch(
                r"[A-Za-z0-9._:-]{1,128}",
                response.headers["x-request-id"],
            )

        explicit = httpx.get(
            f"{stack.ops_url}/healthz",
            headers={"X-Request-ID": "ops-request-123"},
            timeout=5.0,
            trust_env=False,
        )
        assert explicit.status_code == 200
        assert explicit.headers["x-request-id"] == "ops-request-123"

        metrics_body = httpx.get(
            f"{stack.ops_url}/metrics", timeout=5.0, trust_env=False
        ).text
        assert "# HELP asr_http_requests_total" in metrics_body
        assert "asr_http_requests_total{" not in metrics_body

    records = [
        json.loads(line)
        for line in capsys.readouterr().out.splitlines()
        if line.startswith("{")
    ]
    ops_record = next(
        record
        for record in records
        if record.get("event") == "ops.request.completed"
        and record.get("request_id") == "ops-request-123"
    )
    assert ops_record["component"] == "gateway"
    assert ops_record["path"] == "/healthz"
    assert ops_record["status_code"] == 200
    assert ops_record["duration_ms"] >= 0


def test_ops_readiness_uses_control_database_not_manifest_file(
    tmp_path: Path, worker_url: str
) -> None:
    with live_stack(
        tmp_path,
        worker_url,
        gateway_kwargs=_default_gateway_kwargs(),
    ) as stack:
        ready = httpx.get(f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False)
        assert ready.status_code == 200, ready.text
        assert ready.json()["checks"]["control_database"] == "ok"
        assert ready.json()["checks"]["catalog_sync"] == "ok"
        assert "manifest" not in ready.json()["checks"]

        original = stack.files.manifest.read_text(encoding="utf-8")
        stack.files.manifest.write_text("[[[ not valid toml", encoding="utf-8")
        corrupted = httpx.get(
            f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False
        )
        assert corrupted.status_code == 200, corrupted.text

        stack.files.manifest.write_text(
            original.replace('"fake-echo"', '"fake-echo-changed"'), encoding="utf-8"
        )
        changed_response = httpx.get(
            f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False
        )
        assert changed_response.status_code == 200, changed_response.text

        stack.files.manifest.write_text(original, encoding="utf-8")
        control_db = stack.settings.state_directory / "control.sqlite3"
        assert control_db.is_file()
        control_db.unlink()
        missing_control = httpx.get(
            f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False
        )
        assert missing_control.status_code == 503
        assert missing_control.json()["checks"]["control_database"] == "unavailable"


def test_structured_logs_propagate_request_ids_and_redact_sensitive_content(
    tmp_path: Path,
    worker_url: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    with live_stack(
        tmp_path,
        worker_url,
        gateway_kwargs=_default_gateway_kwargs(),
    ) as stack:
        response = httpx.post(
            f"{stack.gateway_url}/v1/audio/transcriptions",
            headers=API_HEADERS,
            files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
            data={"model": "fake-echo"},
            timeout=10.0,
            trust_env=False,
        )
        assert response.status_code == 200, response.text
        generated_request_id = response.headers["x-request-id"]
        assert re.fullmatch(r"[A-Za-z0-9._:-]{1,128}", generated_request_id)

        admin_response = httpx.get(
            f"{stack.gateway_url}/v1/admin/models",
            headers={**ADMIN_HEADERS, "X-Request-ID": "admin-log-request"},
            timeout=5.0,
            trust_env=False,
        )
        assert admin_response.status_code == 200

        submitted = submit_job(
            stack.gateway_url,
            audio,
            request_id="async-origin-request-log",
        )
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["id"]
        wait_for_job_status(stack.gateway_url, job_id, "succeeded")

        unauthorized = httpx.get(
            f"{stack.gateway_url}/v1/models",
            headers={
                "Authorization": "Bearer wrong-api-key-never-log",
                "X-Request-ID": "bad-auth-log-request",
            },
            timeout=5.0,
            trust_env=False,
        )
        assert unauthorized.status_code == 401

    output = capsys.readouterr().out
    assert "wrong-api-key-never-log" not in output
    assert API_KEY not in output
    assert ADMIN_KEY not in output
    assert INTERNAL_TOKEN not in output
    assert "fake worker transcribed" not in output

    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    assert records
    for record in records:
        assert record["timestamp"]
        assert datetime.fromisoformat(record["timestamp"])
        assert record["level"] in {"debug", "info", "warning", "error", "critical"}
        assert record["component"] in {
            "gateway",
            "supervisor",
            "worker-fake",
            "worker-qwen-hf",
            "asr",
        }
        assert record["message"]

    gateway_completed = [
        record
        for record in records
        if record.get("component") == "gateway"
        and record.get("event") == "request.completed"
    ]
    sync_gateway = next(
        record
        for record in gateway_completed
        if record.get("request_id") == generated_request_id
    )
    assert sync_gateway["path"] == "/v1/audio/transcriptions"
    assert sync_gateway["method"] == "POST"
    assert sync_gateway["model_id"] == "fake-echo"
    assert sync_gateway["worker_id"] == "asr-test-stack-fake-echo"
    assert sync_gateway["status_code"] == 200
    assert sync_gateway["duration_ms"] >= 0
    assert sync_gateway["api_key_label"] == "tests"

    admin_gateway = next(
        record
        for record in gateway_completed
        if record.get("request_id") == "admin-log-request"
    )
    assert admin_gateway["path"] == "/v1/admin/models"
    assert admin_gateway["api_key_label"] == "admin"
    assert admin_gateway["status_code"] == 200

    failed_gateway = next(
        record
        for record in gateway_completed
        if record.get("request_id") == "bad-auth-log-request"
    )
    assert failed_gateway["status_code"] == 401
    assert failed_gateway["error_code"] == "invalid_api_key"
    assert failed_gateway["error_type"] == "invalid_request_error"

    supervisor_completed = [
        record
        for record in records
        if record.get("component") == "supervisor"
        and record.get("event") == "request.completed"
        and record.get("request_id") == generated_request_id
    ]
    assert supervisor_completed
    ensure_record = next(
        record
        for record in supervisor_completed
        if record.get("path") == "/v1/workers/fake-echo/ensure"
    )
    assert ensure_record["model_id"] == "fake-echo"
    assert ensure_record["worker_id"] == "asr-test-stack-fake-echo"
    assert ensure_record["status_code"] == 200
    assert ensure_record["duration_ms"] >= 0

    worker_completed = [
        record
        for record in records
        if record.get("component") == "worker-fake"
        and record.get("event") == "request.completed"
        and record.get("request_id") == generated_request_id
    ]
    assert worker_completed
    worker_record = worker_completed[-1]
    assert worker_record["worker_id"] == "worker-fake"
    assert worker_record["model_id"] == "fake-echo"
    assert worker_record["path"] == "/transcribe"
    assert worker_record["status_code"] == 200
    assert worker_record["duration_ms"] >= 0

    assert any(
        record.get("event") == "job.succeeded"
        and record.get("job_id") == job_id
        and record.get("model_id") == "fake-echo"
        and record.get("request_id") == "async-origin-request-log"
        for record in records
    )
    assert any(
        record.get("component") == "worker-fake"
        and record.get("request_id", "").startswith(f"{job_id}-chunk-")
        and record.get("request_id", "").endswith("-async-origin-request-log")
        and record.get("model_id") == "fake-echo"
        for record in records
    )
