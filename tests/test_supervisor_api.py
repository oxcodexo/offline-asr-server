from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asr_supervisor.app import create_supervisor_app
from asr_supervisor.health import HttpWorkerHealthProbe
from asr_supervisor.logging_setup import configure_logging
from tests.supervisor_support import (
    FakeDockerClient,
    StaticAddressResolver,
    SupervisorFiles,
    fake_model_spec,
    write_supervisor_files,
)
from tests.support import INTERNAL_TOKEN, control_fake_worker

AUTH_HEADERS = {"Authorization": f"Bearer {INTERNAL_TOKEN}"}


def make_client(
    files: SupervisorFiles,
    docker: FakeDockerClient,
    worker_url: str,
) -> TestClient:
    config = files.load()
    app = create_supervisor_app(
        config,
        docker=docker,
        health=HttpWorkerHealthProbe(),
        address_resolver=StaticAddressResolver(worker_url),
    )
    return TestClient(app)


def test_supervisor_api_requires_internal_token_and_rejects_bad_models(
    tmp_path: Path, worker_url: str
) -> None:
    models = [
        fake_model_spec(tmp_path, "fake-echo", aliases=["echo"]),
        fake_model_spec(tmp_path, "disabled-model", enabled=False),
    ]
    files = write_supervisor_files(
        tmp_path,
        models=models,
        health_check_interval_seconds=60.0,
        idle_check_interval_seconds=60.0,
    )
    docker = FakeDockerClient()

    with make_client(files, docker, worker_url) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/healthz").json()["service"] == "asr-supervisor"

        for path, method in [
            ("/v1/workers", "GET"),
            ("/v1/workers/fake-echo", "GET"),
            ("/v1/workers/fake-echo/ensure", "POST"),
            ("/v1/workers/fake-echo/release", "POST"),
            ("/v1/workers/fake-echo/stop", "POST"),
        ]:
            unauthorized = client.request(method, path)
            assert unauthorized.status_code == 401, path
            assert unauthorized.json()["error"]["code"] == "unauthorized"
            assert unauthorized.headers["www-authenticate"] == "Bearer"

            wrong = client.request(
                method,
                path,
                headers={"Authorization": "Bearer wrong-token"},
            )
            assert wrong.status_code == 401, path

        assert docker.specs == []

        missing = client.get("/v1/workers/missing-model", headers=AUTH_HEADERS)
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "model_not_found"

        disabled = client.post(
            "/v1/workers/disabled-model/ensure", headers=AUTH_HEADERS
        )
        assert disabled.status_code == 404
        assert disabled.json()["error"]["code"] == "model_not_found"
        assert docker.specs == []

        listing = client.get("/v1/workers", headers=AUTH_HEADERS)
        assert listing.status_code == 200
        assert [worker["model_id"] for worker in listing.json()["workers"]] == [
            "fake-echo"
        ]


def test_supervisor_ensure_alias_release_status_and_stop(
    tmp_path: Path, worker_url: str
) -> None:
    models = [fake_model_spec(tmp_path, "fake-echo", aliases=["echo"])]
    files = write_supervisor_files(
        tmp_path,
        models=models,
        stack_id="test-stack",
        health_check_interval_seconds=60.0,
        idle_check_interval_seconds=60.0,
    )
    docker = FakeDockerClient()

    with make_client(files, docker, worker_url) as client:
        ensured = client.post(
            "/v1/workers/echo/ensure",
            headers={**AUTH_HEADERS, "X-Request-ID": "ensure-request-1"},
            json={"request_id": "ensure-request-1"},
        )
        assert ensured.status_code == 200, ensured.text
        payload = ensured.json()
        assert payload["model_id"] == "fake-echo"
        assert payload["worker_id"] == "asr-test-stack-fake-echo"
        assert payload["state"] == "running"
        assert payload["address"] == worker_url
        assert payload["container_id"]
        assert payload["started"] is True
        lease_id = payload["lease_id"]
        assert lease_id

        assert len(docker.specs_for_model("fake-echo")) == 1
        spec = docker.specs_for_model("fake-echo")[0]
        assert spec.image == "asr/worker-fake:0.1.0"
        assert spec.labels["asr.managed"] == "true"
        assert spec.labels["asr.stack"] == "test-stack"
        assert spec.labels["asr.model-id"] == "fake-echo"
        assert spec.env["ASR_WORKER_INTERNAL_TOKEN"] == INTERNAL_TOKEN

        status = client.get("/v1/workers/fake-echo", headers=AUTH_HEADERS)
        assert status.status_code == 200
        assert status.json()["state"] == "running"
        assert status.json()["active_leases"] == 1
        assert status.json()["gpu_ids"] == [0]
        assert status.json()["container_id"] == payload["container_id"]

        released = client.post(
            "/v1/workers/fake-echo/release",
            headers=AUTH_HEADERS,
            json={"lease_id": lease_id},
        )
        assert released.status_code == 200
        assert released.json() == {"model_id": "fake-echo", "active_leases": 0}

        stopped = client.post("/v1/workers/echo/stop", headers=AUTH_HEADERS)
        assert stopped.status_code == 200
        assert stopped.json() == {
            "model_id": "fake-echo",
            "state": "stopped",
            "stopped": True,
        }
        assert docker.containers_for_model("fake-echo") == []
        assert docker.specs_for_model("fake-echo")[0].name == "asr-test-stack-fake-echo"


def test_supervisor_startup_failure_returns_503_and_degrades_readiness(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_supervisor_files(
        tmp_path,
        models=[fake_model_spec(tmp_path, "slow-model")],
        startup_timeout_seconds=0.08,
        health_poll_interval_seconds=0.01,
        request_timeout_seconds=0.05,
        health_check_interval_seconds=60.0,
        idle_check_interval_seconds=60.0,
    )
    docker = FakeDockerClient()
    control_fake_worker(worker_url, health_failing=True)
    try:
        with make_client(files, docker, worker_url) as client:
            failed = client.post(
                "/v1/workers/slow-model/ensure",
                headers=AUTH_HEADERS,
                json={"request_id": "req-startup-failure"},
            )

            assert failed.status_code == 503
            assert failed.headers["retry-after"] == "5"
            assert failed.json()["error"]["code"] == "worker_startup_timeout"
            assert "slow-model" in failed.json()["error"]["message"]
            assert docker.containers_for_model("slow-model") == []
            assert docker.removed_ids

            degraded = client.get("/readyz")
            assert degraded.status_code == 503
            assert degraded.json() == {
                "status": "degraded",
                "unhealthy_models": ["slow-model"],
            }

            control_fake_worker(worker_url, health_failing=False, health_fail_count=0)
            recovered = client.post(
                "/v1/workers/slow-model/ensure",
                headers=AUTH_HEADERS,
            )
            assert recovered.status_code == 200, recovered.text
            healthy = client.get("/readyz")
            assert healthy.status_code == 200
            assert healthy.json() == {"status": "ok", "unhealthy_models": []}
            client.post(
                "/v1/workers/slow-model/release",
                headers=AUTH_HEADERS,
                json={"lease_id": recovered.json()["lease_id"]},
            )
    finally:
        control_fake_worker(worker_url, health_failing=False, health_fail_count=0)


def test_supervisor_emits_structured_json_logs_with_ids_and_correlation(
    tmp_path: Path,
    worker_url: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    files = write_supervisor_files(
        tmp_path,
        models=[fake_model_spec(tmp_path, "fake-echo")],
        stack_id="test-stack",
        health_check_interval_seconds=60.0,
        idle_check_interval_seconds=60.0,
    )
    docker = FakeDockerClient()
    with make_client(files, docker, worker_url) as client:
        response = client.post(
            "/v1/workers/fake-echo/ensure",
            headers={**AUTH_HEADERS, "X-Request-ID": "supervisor-log-request"},
        )
        assert response.status_code == 200
        client.post(
            "/v1/workers/fake-echo/release",
            headers=AUTH_HEADERS,
            json={"lease_id": response.json()["lease_id"]},
        )

    captured = capsys.readouterr()
    records = [
        json.loads(line) for line in captured.out.splitlines() if line.startswith("{")
    ]
    started = [
        record for record in records if record.get("event") == "worker.container.started"
    ]
    assert started
    record = started[0]
    assert record["component"] == "supervisor"
    assert record["model_id"] == "fake-echo"
    assert record["worker_id"] == "asr-test-stack-fake-echo"
    assert record["adapter"] == "fake"
    assert record["request_id"] == "supervisor-log-request"
    assert record["address"] == worker_url

    completed = [
        record
        for record in records
        if record.get("event") == "request.completed"
        and record.get("request_id") == "supervisor-log-request"
        and record.get("method") == "POST"
    ]
    assert completed
    assert completed[0]["model_id"] == "fake-echo"
    assert completed[0]["worker_id"] == "asr-test-stack-fake-echo"
    assert completed[0]["status_code"] == 200
    assert INTERNAL_TOKEN not in captured.out
    assert INTERNAL_TOKEN not in captured.err
