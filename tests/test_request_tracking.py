"""Sync request tracking, cancellation, retention, and admin visibility tests."""

from __future__ import annotations

import concurrent.futures
import time
from pathlib import Path
from typing import cast

import httpx
from fastapi import FastAPI
from fastapi.testclient import TestClient

from asr_gateway import create_app
from tests.supervisor_support import serve_app, wait_until
from tests.support import (
    ADMIN_HEADERS,
    GatewayFiles,
    WholeAudioSpeechDetector,
    assert_no_files,
    control_fake_worker,
    fake_worker_state,
    generate_audio,
    release_fake_worker,
    write_gateway_files,
)

ADMIN_KEY = "sk-test-admin-key"
ALPHA_KEY = "sk-alpha-request-key"
BETA_KEY = "sk-beta-request-key"


class ManualClock:
    def __init__(self, now: float = 1_700_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _files(
    root: Path,
    worker_url: str,
    *,
    retention_seconds: float = 100.0,
    cleanup_interval_seconds: float = 0.05,
    sync_max_duration_seconds: float = 120.0,
) -> GatewayFiles:
    return write_gateway_files(
        root,
        worker_url=worker_url,
        admin_key=ADMIN_KEY,
        retention_seconds=retention_seconds,
        cleanup_interval_seconds=cleanup_interval_seconds,
        sync_max_duration_seconds=sync_max_duration_seconds,
        api_keys=[
            {"label": "alpha", "key": ALPHA_KEY, "rate_limit_per_minute": 100_000},
            {"label": "beta", "key": BETA_KEY, "rate_limit_per_minute": 100_000},
        ],
    )


def _headers(key: str = ALPHA_KEY) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def _make_app(files: GatewayFiles, *, clock: ManualClock | None = None) -> FastAPI:
    return create_app(
        files.config,
        files.secrets,
        vad_detector=WholeAudioSpeechDetector(),
        clock=clock,
    )


def _post_sync(
    client: TestClient,
    audio: Path,
    *,
    key: str = ALPHA_KEY,
    request_id: str | None = None,
    response_format: str | None = None,
) -> httpx.Response:
    headers = _headers(key)
    if request_id is not None:
        headers["X-Request-ID"] = request_id
    data = {"model": "fake-echo"}
    if response_format is not None:
        data["response_format"] = response_format
    return cast(
        httpx.Response,
        client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
            data=data,
        ),
    )


def _post_sync_url(
    base_url: str,
    audio: Path,
    *,
    key: str,
    request_id: str,
) -> httpx.Response:
    return httpx.post(
        f"{base_url}/v1/audio/transcriptions",
        headers={
            "Authorization": f"Bearer {key}",
            "X-Request-ID": request_id,
        },
        files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
        data={"model": "fake-echo"},
        timeout=15.0,
        trust_env=False,
    )


def _get_request(client: TestClient, request_id: str, *, key: str = ALPHA_KEY) -> httpx.Response:
    return cast(
        httpx.Response,
        client.get(f"/v1/requests/{request_id}", headers=_headers(key)),
    )


def test_sync_request_status_tracks_supplied_and_generated_ids_with_ownership(
    tmp_path: Path, worker_url: str
) -> None:
    files = _files(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    clock = ManualClock(1000.0)
    app = _make_app(files, clock=clock)

    with TestClient(app) as client:
        response = _post_sync(
            client,
            audio,
            request_id="alpha-sync-1",
            response_format="verbose_json",
        )
        assert response.status_code == 200, response.text
        assert response.headers["x-request-id"] == "alpha-sync-1"

        status_response = _get_request(client, "alpha-sync-1")
        assert status_response.status_code == 200, status_response.text
        body = status_response.json()
        assert body["request_id"] == "alpha-sync-1"
        assert body["id"] == "alpha-sync-1"
        assert body["status"] == "succeeded"
        assert body["model"] == "fake-echo"
        assert body["response_format"] == "verbose_json"
        assert body["created_at"] == 1000.0
        assert body["finished_at"] == 1000.0
        assert body["expires_at"] == 1100.0
        assert body["cancel_requested"] is False
        assert body["work_may_continue"] is False
        assert body["error"] is None

        generated = _post_sync(client, audio)
        assert generated.status_code == 200, generated.text
        generated_id = generated.headers["x-request-id"]
        assert generated_id
        assert generated_id != "alpha-sync-1"
        generated_status = _get_request(client, generated_id)
        assert generated_status.status_code == 200
        assert generated_status.json()["status"] == "succeeded"

        # Another regular key cannot inspect or cancel the request and its list
        # only contains its own tracked requests.
        assert _get_request(client, "alpha-sync-1", key=BETA_KEY).status_code == 404
        beta_cancel = client.post("/v1/requests/alpha-sync-1/cancel", headers=_headers(BETA_KEY))
        assert beta_cancel.status_code == 404
        assert beta_cancel.json()["error"]["code"] == "request_not_found"
        beta_list = client.get("/v1/requests", headers=_headers(BETA_KEY))
        assert beta_list.status_code == 200
        assert beta_list.json()["total"] == 0
        assert beta_list.json()["data"] == []

        alpha_list = client.get("/v1/requests", headers=_headers(ALPHA_KEY))
        assert alpha_list.status_code == 200
        listed = alpha_list.json()
        assert listed["object"] == "list"
        assert listed["total"] == 2
        assert {item["request_id"] for item in listed["data"]} == {
            "alpha-sync-1",
            generated_id,
        }

    # Metadata only: no transcript body or audio artifacts are stored/exposed.
    assert_no_files(files.state)


def test_failed_sync_request_records_terminal_failure_state(
    tmp_path: Path, worker_url: str
) -> None:
    files = _files(tmp_path, worker_url, sync_max_duration_seconds=1.0)
    audio = generate_audio(tmp_path / "long.wav", seconds=2.0)
    short_audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    app = _make_app(files, clock=ManualClock(500.0))

    with TestClient(app) as client:
        rejected = _post_sync(client, audio, request_id="too-long")
        assert rejected.status_code == 422
        assert rejected.json()["error"]["code"] == "sync_duration_exceeded"

        status_response = _get_request(client, "too-long")
        assert status_response.status_code == 200, status_response.text
        body = status_response.json()
        assert body["status"] == "failed"
        assert body["error"]["code"] == "sync_duration_exceeded"
        assert body["expires_at"] == 600.0
        assert body["work_may_continue"] is False

        control_fake_worker(worker_url, fail_next=1, failure_status=500)
        failed = _post_sync(client, short_audio, request_id="worker-failure")
        assert failed.status_code == 503
        assert failed.json()["error"]["code"] == "worker_unavailable"
        failed_body = _get_request(client, "worker-failure").json()
        assert failed_body["status"] == "failed"
        assert failed_body["error"]["code"] == "worker_unavailable"


def test_sync_request_cancel_queued_and_inflight_work_may_continue(
    tmp_path: Path, worker_url: str
) -> None:
    files = _files(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    clock = ManualClock(1000.0)
    app = _make_app(files, clock=clock)
    alpha_headers = _headers(ALPHA_KEY)

    with (
        serve_app(app) as base_url,
        concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool,
    ):
        control_fake_worker(worker_url, block_all=True)
        try:
            inflight = pool.submit(
                _post_sync_url,
                base_url,
                audio,
                key=ALPHA_KEY,
                request_id="inflight-1",
            )
            wait_until(
                lambda: (
                    fake_worker_state(worker_url)["in_flight"] == 1
                    and _get_request(client_status(app, base_url), "inflight-1")
                    .json()
                    .get("status")
                    == "running"
                ),
                message="in-flight sync request did not start",
            )

            cancel_running = httpx.post(
                f"{base_url}/v1/requests/inflight-1/cancel",
                headers=alpha_headers,
                timeout=5.0,
                trust_env=False,
            )
            assert cancel_running.status_code == 200, cancel_running.text
            running_body = cancel_running.json()
            assert running_body["status"] == "running"
            assert running_body["cancel_requested"] is True
            assert running_body["work_may_continue"] is True
            assert running_body["cancellation"]["work_may_continue"] is True

            still_running = httpx.get(
                f"{base_url}/v1/requests/inflight-1",
                headers=alpha_headers,
                timeout=5.0,
                trust_env=False,
            )
            assert still_running.status_code == 200
            assert still_running.json()["status"] == "running"
            assert still_running.json()["cancel_requested"] is True
            assert still_running.json()["work_may_continue"] is True

            queued = pool.submit(
                _post_sync_url,
                base_url,
                audio,
                key=ALPHA_KEY,
                request_id="queued-1",
            )
            wait_until(
                lambda: (
                    app.state.schedulers.snapshot()["fake-echo"]["queued_sync"] == 1
                    and httpx.get(
                        f"{base_url}/v1/requests/queued-1",
                        headers=alpha_headers,
                        timeout=5.0,
                        trust_env=False,
                    ).json()["status"]
                    == "queued"
                ),
                message="second sync request did not queue",
            )
            cancel_queued = httpx.post(
                f"{base_url}/v1/requests/queued-1/cancel",
                headers=alpha_headers,
                timeout=5.0,
                trust_env=False,
            )
            assert cancel_queued.status_code == 200, cancel_queued.text
            queued_body = cancel_queued.json()
            assert queued_body["status"] == "cancelled"
            assert queued_body["cancel_requested"] is True
            assert queued_body["work_may_continue"] is False
            assert queued_body["expires_at"] == 1100.0

            queued_result = queued.result(timeout=5.0)
            assert queued_result.status_code == 409
            assert queued_result.json()["error"]["code"] == "request_cancelled"

            release_fake_worker(worker_url, count=1)
            inflight_result = inflight.result(timeout=10.0)
            assert inflight_result.status_code == 409
            assert inflight_result.json()["error"]["code"] == "request_cancelled"
            wait_until(
                lambda: (
                    httpx.get(
                        f"{base_url}/v1/requests/inflight-1",
                        headers=alpha_headers,
                        timeout=5.0,
                        trust_env=False,
                    ).json()["status"]
                    == "cancelled"
                ),
                message="in-flight request did not settle as cancelled",
            )
            settled = httpx.get(
                f"{base_url}/v1/requests/inflight-1",
                headers=alpha_headers,
                timeout=5.0,
                trust_env=False,
            ).json()
            assert settled["work_may_continue"] is False
            assert fake_worker_state(worker_url)["request_count"] == 1
            assert fake_worker_state(worker_url)["request_order"][0]["request_id"] == "inflight-1"
        finally:
            control_fake_worker(worker_url, block_all=False)
            release_fake_worker(worker_url, count=10)

    cancels, total = app.state.audit_service.list(action="requests.cancel")
    assert total >= 2
    assert {record.target for record in cancels} >= {"inflight-1", "queued-1"}
    metrics_body = app.state.metrics.render()
    assert 'asr_sync_requests_total{model="fake-echo",status="cancelled"} 2' in metrics_body
    assert (
        "asr_sync_request_cancellations_total"
        '{model="fake-echo",outcome="work_may_continue"} 1' in metrics_body
    )
    assert (
        'asr_sync_request_cancellations_total{model="fake-echo",outcome="cancelled"} 1'
        in metrics_body
    )


def client_status(app: FastAPI, base_url: str) -> TestClient:
    """Return a lightweight TestClient without re-entering lifespan."""

    return cast(TestClient, httpx.Client(base_url=base_url, trust_env=False))


def test_sync_request_retention_cleanup_preserves_active_work(
    tmp_path: Path, worker_url: str
) -> None:
    files = _files(tmp_path, worker_url, retention_seconds=100.0)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    clock = ManualClock(1000.0)
    app = _make_app(files, clock=clock)

    with TestClient(app) as client:
        response = _post_sync(client, audio, request_id="retain-me")
        assert response.status_code == 200, response.text
        assert _get_request(client, "retain-me").json()["expires_at"] == 1100.0

        clock.advance(50.0)
        time.sleep(0.15)
        assert _get_request(client, "retain-me").status_code == 200

        clock.advance(60.0)
        wait_until(
            lambda: _get_request(client, "retain-me").status_code == 404,
            timeout=3.0,
            message="expired sync request metadata was not purged",
        )

    active_files = _files(tmp_path / "active", worker_url, retention_seconds=100.0)
    active_clock = ManualClock(1000.0)
    active_app = _make_app(active_files, clock=active_clock)
    with (
        serve_app(active_app) as base_url,
        concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
    ):
        control_fake_worker(worker_url, block_all=True)
        try:
            future = pool.submit(
                _post_sync_url,
                base_url,
                audio,
                key=ALPHA_KEY,
                request_id="active-1",
            )
            wait_until(
                lambda: (
                    fake_worker_state(worker_url)["in_flight"] == 1
                    and _get_request(client_status(active_app, base_url), "active-1")
                    .json()
                    .get("status")
                    == "running"
                ),
                message="active request did not start",
            )
            active_clock.advance(1000.0)
            time.sleep(0.2)
            active = httpx.get(
                f"{base_url}/v1/requests/active-1",
                headers=_headers(ALPHA_KEY),
                timeout=5.0,
                trust_env=False,
            )
            assert active.status_code == 200
            assert active.json()["status"] == "running"
            release_fake_worker(worker_url, count=1)
            result = future.result(timeout=10.0)
            assert result.status_code == 200, result.text
            completed = httpx.get(
                f"{base_url}/v1/requests/active-1",
                headers=_headers(ALPHA_KEY),
                timeout=5.0,
                trust_env=False,
            ).json()
            assert completed["status"] == "succeeded"
            assert completed["expires_at"] == 2100.0
        finally:
            control_fake_worker(worker_url, block_all=False)
            release_fake_worker(worker_url, count=10)


def test_admin_requests_list_search_auth_and_detail(tmp_path: Path, worker_url: str) -> None:
    files = _files(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    app = _make_app(files, clock=ManualClock(1000.0))

    with TestClient(app) as client:
        assert (
            _post_sync(client, audio, key=ALPHA_KEY, request_id="alpha-success").status_code == 200
        )
        control_fake_worker(
            worker_url,
            fail_next=1,
            failure_status=500,
            failure_message="deterministic failure",
        )
        assert _post_sync(client, audio, key=ALPHA_KEY, request_id="alpha-fail").status_code == 503
        assert _post_sync(client, audio, key=BETA_KEY, request_id="beta-success").status_code == 200

        unauthenticated = client.get("/v1/admin/requests")
        assert unauthenticated.status_code == 401
        regular = client.get("/v1/admin/requests", headers=_headers(ALPHA_KEY))
        assert regular.status_code in {401, 403}

        listing = client.get("/v1/admin/requests", headers=ADMIN_HEADERS)
        assert listing.status_code == 200, listing.text
        body = listing.json()
        assert body["object"] == "list"
        assert body["total"] == 3
        assert {item["request_id"] for item in body["data"]} == {
            "alpha-success",
            "alpha-fail",
            "beta-success",
        }
        assert "text" not in body["data"][0]
        assert body["summary"]["by_status"] == {
            "queued": 0,
            "running": 0,
            "succeeded": 2,
            "failed": 1,
            "cancelled": 0,
        }

        filtered = client.get(
            "/v1/admin/requests?owner=alpha&status=failed&model=fake-echo",
            headers=ADMIN_HEADERS,
        )
        assert filtered.status_code == 200
        assert filtered.json()["total"] == 1
        entry = filtered.json()["data"][0]
        assert entry["request_id"] == "alpha-fail"
        assert entry["owner"] == "alpha"
        assert entry["owner_key_id"]
        assert entry["error"]["code"] == "worker_unavailable"
        assert entry["work_may_continue"] is False

        searched = client.get("/v1/admin/requests?search=beta", headers=ADMIN_HEADERS)
        assert searched.status_code == 200
        assert [item["request_id"] for item in searched.json()["data"]] == ["beta-success"]
        exact = client.get("/v1/admin/requests?request_id=alpha-success", headers=ADMIN_HEADERS)
        assert exact.status_code == 200
        assert exact.json()["total"] == 1

        invalid_status = client.get("/v1/admin/requests?status=bogus", headers=ADMIN_HEADERS)
        assert invalid_status.status_code == 422
        mismatch = client.get("/v1/admin/requests?owner=a&api_key_label=b", headers=ADMIN_HEADERS)
        assert mismatch.status_code == 422

        detail = client.get("/v1/admin/requests/alpha-success", headers=ADMIN_HEADERS)
        assert detail.status_code == 200, detail.text
        assert detail.json()["request_id"] == "alpha-success"
        assert detail.json()["owner"] == "alpha"
        missing = client.get("/v1/admin/requests/missing-request", headers=ADMIN_HEADERS)
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "request_not_found"

        audit = client.get("/v1/admin/audit?action=requests.", headers=ADMIN_HEADERS).json()
        actions = {item["action"] for item in audit["data"]}
        assert {"requests.create", "requests.complete", "requests.fail"} <= actions

        # Admin UI visibility uses the existing session login and CSRF conventions.
        unauthenticated_ui = client.get("/admin/requests", follow_redirects=False)
        assert unauthenticated_ui.status_code in {302, 303, 401}
        login = client.post("/admin/login", data={"key": ADMIN_KEY})
        assert login.status_code == 200, login.text
        page = client.get("/admin/requests?search=beta")
        assert page.status_code == 200, page.text
        assert "Sync requests" in page.text
        assert "beta-success" in page.text
        assert "alpha-success" not in page.text
