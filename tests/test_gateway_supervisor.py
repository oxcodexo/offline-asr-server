from __future__ import annotations

import asyncio
import concurrent.futures
import json
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from asr_gateway.app import create_app_from_settings
from asr_gateway.config import load_settings
from asr_gateway.logging_setup import configure_logging
from asr_gateway.ops import create_ops_app
from asr_gateway.supervisor_client import SupervisorClient, SupervisorUnavailable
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
    API_HEADERS,
    API_KEY,
    INTERNAL_TOKEN,
    WholeAudioSpeechDetector,
    assert_no_files,
    control_fake_worker,
    fake_worker_state,
    fetch_job,
    free_port,
    generate_audio,
    post_transcription,
    submit_job,
    write_gateway_files,
)


def write_supervised_gateway_files(
    root: Path,
    supervisor_url: str,
    *,
    worker_url: str,
    gateway_kwargs: dict[str, Any] | None = None,
) -> tuple[Path, Path]:
    files = write_gateway_files(
        root,
        worker_url=worker_url,
        port=8080,
        **(gateway_kwargs or {}),
    )
    with files.config.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[supervisor]\n"
            f"base_url = {json.dumps(supervisor_url)}\n"
            "request_timeout_seconds = 5\n"
            "health_timeout_seconds = 1\n"
        )
    return files.config, files.secrets


def make_gateway_apps(
    tmp_path: Path,
    supervisor_url: str,
    *,
    worker_url: str,
    gateway_kwargs: dict[str, Any] | None = None,
) -> tuple[FastAPI, FastAPI]:
    config, secrets = write_supervised_gateway_files(
        tmp_path / "gateway",
        supervisor_url,
        worker_url=worker_url,
        gateway_kwargs=gateway_kwargs,
    )
    settings = load_settings(config, secrets)
    app = create_app_from_settings(settings, vad_detector=WholeAudioSpeechDetector())
    ops = create_ops_app(settings, app.state.worker_router)
    return app, ops


def make_supervisor(
    tmp_path: Path,
    worker_url: str,
    *,
    startup_timeout_seconds: float = 5.0,
    health_poll_interval_seconds: float = 0.01,
    request_timeout_seconds: float = 0.5,
) -> tuple[FastAPI, FakeDockerClient]:
    root = tmp_path / "supervisor"
    files = write_supervisor_files(
        root,
        models=[fake_model_spec(root, "fake-echo")],
        health_check_interval_seconds=60.0,
        idle_check_interval_seconds=60.0,
        startup_timeout_seconds=startup_timeout_seconds,
        health_poll_interval_seconds=health_poll_interval_seconds,
        request_timeout_seconds=request_timeout_seconds,
    )
    docker = FakeDockerClient()
    config = files.load()
    supervisor_app = create_supervisor_app(
        config,
        docker=docker,
        health=HttpWorkerHealthProbe(),
        address_resolver=StaticAddressResolver(worker_url),
    )
    return supervisor_app, docker


@contextmanager
def served_stack(
    tmp_path: Path,
    supervisor_app: FastAPI,
    *,
    worker_url: str,
    gateway_kwargs: dict[str, Any] | None = None,
) -> Iterator[tuple[str, str]]:
    with ExitStack() as stack:
        supervisor_url = stack.enter_context(serve_app(supervisor_app))
        app, ops = make_gateway_apps(
            tmp_path,
            supervisor_url,
            worker_url=worker_url,
            gateway_kwargs=gateway_kwargs,
        )
        gateway_url = stack.enter_context(serve_app(app))
        ops_url = stack.enter_context(serve_app(ops))
        yield gateway_url, ops_url


def build_transcription_request(
    audio: Path, *, request_id: str
) -> dict[str, object]:
    return {
        "headers": {**API_HEADERS, "X-Request-ID": request_id},
        "files": {"file": (audio.name, audio.read_bytes(), "audio/wav")},
        "data": {"model": "fake-echo"},
    }


def test_gateway_queues_concurrent_requests_through_supervisor_cold_start(
    tmp_path: Path, worker_url: str
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    control_fake_worker(worker_url, health_fail_count=30)
    supervisor_app, docker = make_supervisor(
        tmp_path,
        worker_url,
        startup_timeout_seconds=5.0,
        health_poll_interval_seconds=0.02,
        request_timeout_seconds=0.5,
    )
    try:
        with served_stack(
            tmp_path,
            supervisor_app,
            worker_url=worker_url,
            gateway_kwargs={"worker_concurrency": 4},
        ) as (
            gateway_url,
            _ops_url,
        ):
            request_ids = [f"cold-start-{index}" for index in range(4)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                futures = [
                    pool.submit(
                        post_transcription,
                        gateway_url,
                        audio,
                        request_id=request_id,
                    )
                    for request_id in request_ids
                ]
                responses = [future.result(timeout=15) for future in futures]

            assert [response.status_code for response in responses] == [200, 200, 200, 200]
            assert all(response.json()["text"] for response in responses)
            # The manifest's direct worker_url points to a closed port; success
            # proves the gateway used the supervisor-provided worker address.
            assert len(docker.specs_for_model("fake-echo")) == 1
            assert fake_worker_state(worker_url)["request_count"] == 4
            for response, request_id in zip(responses, request_ids, strict=True):
                assert response.headers["x-request-id"] == request_id
    finally:
        control_fake_worker(worker_url, health_failing=False, health_fail_count=0)


def test_gateway_sync_wait_timeout_covers_cold_start_without_cancelling_startup(
    tmp_path: Path, worker_url: str
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    control_fake_worker(worker_url, health_fail_count=30)
    supervisor_app, docker = make_supervisor(
        tmp_path,
        worker_url,
        startup_timeout_seconds=5.0,
        health_poll_interval_seconds=0.02,
        request_timeout_seconds=0.5,
    )
    try:
        with served_stack(
            tmp_path,
            supervisor_app,
            worker_url=worker_url,
            gateway_kwargs={
                "worker_concurrency": 2,
                "sync_max_wait_seconds": 0.15,
            },
        ) as (gateway_url, _ops_url):
            first_job = submit_job(gateway_url, audio)
            assert first_job.status_code == 202, first_job.text
            job_id = first_job.json()["id"]
            wait_until(
                lambda: supervisor_app.state.manager.status("fake-echo").state
                == "starting",
                message="async job did not trigger the shared cold startup",
            )

            started = time.monotonic()
            timed_out = post_transcription(
                gateway_url, audio, request_id="cold-start-timeout"
            )
            elapsed = time.monotonic() - started
            assert timed_out.status_code == 503
            assert elapsed < 2.0
            assert timed_out.headers["retry-after"] == "5"
            error = timed_out.json()["error"]
            assert error["type"] == "server_error"
            assert error["code"] == "sync_wait_timeout"
            assert "fake-echo" in error["message"]
            assert_no_files(tmp_path / "gateway" / "state" / "requests")
            assert fake_worker_state(worker_url)["request_count"] == 0

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if supervisor_app.state.manager.status("fake-echo").state == "running":
                    break
                time.sleep(0.01)
            else:
                raise AssertionError("shared cold startup did not finish")

            assert len(docker.specs_for_model("fake-echo")) == 1
            wait_until(
                lambda: fetch_job(gateway_url, job_id)["status"] == "succeeded",
                timeout=10.0,
                message="async job sharing the cold startup did not finish",
            )
            recovered = post_transcription(
                gateway_url, audio, request_id="cold-start-recovered"
            )
            assert recovered.status_code == 200, recovered.text
            assert fake_worker_state(worker_url)["request_count"] == 2
            assert len(docker.specs_for_model("fake-echo")) == 1
            wait_until(
                lambda: supervisor_app.state.manager.status(
                    "fake-echo"
                ).active_leases
                == 0,
                message="timed-out request leaked a supervisor worker lease",
            )
    finally:
        control_fake_worker(worker_url, health_failing=False, health_fail_count=0)


def test_async_job_queue_is_bounded_during_cold_start_and_recovers(
    tmp_path: Path, worker_url: str
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    control_fake_worker(worker_url, health_failing=True)
    supervisor_app, docker = make_supervisor(
        tmp_path,
        worker_url,
        startup_timeout_seconds=5.0,
        health_poll_interval_seconds=0.02,
        request_timeout_seconds=0.5,
    )
    try:
        with served_stack(
            tmp_path,
            supervisor_app,
            worker_url=worker_url,
            gateway_kwargs={
                "worker_concurrency": 1,
                "max_queued_jobs_per_model": 1,
            },
        ) as (gateway_url, _ops_url):
            first = submit_job(gateway_url, audio)
            assert first.status_code == 202, first.text
            first_id = first.json()["id"]
            wait_until(
                lambda: fetch_job(gateway_url, first_id)["status"] == "running",
                message="first job did not become active during cold start",
            )

            second = submit_job(gateway_url, audio)
            assert second.status_code == 202, second.text
            second_id = second.json()["id"]
            assert second.json()["status"] == "queued"

            rejected = submit_job(gateway_url, audio)
            assert rejected.status_code == 503
            assert rejected.headers["retry-after"] == "5"
            assert rejected.json()["error"]["code"] == "queue_full"

            control_fake_worker(
                worker_url, health_failing=False, health_fail_count=0
            )
            wait_until(
                lambda: (
                    fetch_job(gateway_url, first_id)["status"] == "succeeded"
                    and fetch_job(gateway_url, second_id)["status"] == "succeeded"
                ),
                timeout=10.0,
                message="queued cold-start jobs did not recover",
            )
            assert len(docker.specs_for_model("fake-echo")) == 1
            assert fake_worker_state(worker_url)["request_count"] == 2
    finally:
        control_fake_worker(
            worker_url, health_failing=False, health_fail_count=0
        )


def test_gateway_startup_failure_returns_503_and_degraded_readiness(
    tmp_path: Path, worker_url: str
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    supervisor_app, docker = make_supervisor(
        tmp_path,
        worker_url,
        startup_timeout_seconds=0.08,
        health_poll_interval_seconds=0.01,
        request_timeout_seconds=0.05,
    )
    control_fake_worker(worker_url, health_failing=True)
    try:
        with served_stack(tmp_path, supervisor_app, worker_url=worker_url) as (
            gateway_url,
            ops_url,
        ):
            failed = post_transcription(
                gateway_url, audio, request_id="startup-failure-request"
            )
            assert failed.status_code == 503
            assert failed.headers["retry-after"] == "5"
            error = failed.json()["error"]
            assert error["code"] == "worker_startup_timeout"
            assert "fake-echo" in error["message"]
            assert docker.containers_for_model("fake-echo") == []

            degraded = httpx.get(f"{ops_url}/readyz", timeout=5.0, trust_env=False)
            assert degraded.status_code == 503
            assert degraded.json()["status"] == "degraded"
            assert "fake-echo" in degraded.json()["checks"]["control_plane"]
            healthy_live = httpx.get(f"{ops_url}/healthz", timeout=5.0, trust_env=False)
            assert healthy_live.status_code == 200
            assert healthy_live.json() == {"status": "ok"}

            control_fake_worker(worker_url, health_failing=False, health_fail_count=0)
            recovered = post_transcription(
                gateway_url, audio, request_id="startup-recovered-request"
            )
            assert recovered.status_code == 200, recovered.text
            wait_until(
                lambda: httpx.get(
                    f"{ops_url}/readyz", timeout=5.0, trust_env=False
                ).status_code
                == 200,
                timeout=5.0,
                message="gateway did not resynchronize its catalog after recovery",
            )
            ready = httpx.get(f"{ops_url}/readyz", timeout=5.0, trust_env=False)
            assert ready.status_code == 200
            assert ready.json()["status"] == "ok"
    finally:
        control_fake_worker(worker_url, health_failing=False, health_fail_count=0)


def test_gateway_unreachable_supervisor_returns_503_and_degraded_readiness(
    tmp_path: Path,
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    dead_url = f"http://127.0.0.1:{free_port()}"
    app, ops = make_gateway_apps(tmp_path, dead_url, worker_url=dead_url)

    with TestClient(app) as client, TestClient(ops) as ops_client:
        request = build_transcription_request(audio, request_id="dead-supervisor")
        response = client.post(
            "/v1/audio/transcriptions",
            headers=request["headers"],
            files=request["files"],
            data=request["data"],
        )
        assert response.status_code == 503
        assert response.headers["retry-after"] == "5"
        assert response.json()["error"]["code"] == "worker_unavailable"

        degraded = ops_client.get("/readyz")
        assert degraded.status_code == 503
        assert degraded.json()["status"] == "degraded"
        assert "supervisor" in degraded.json()["checks"]["control_plane"]
        assert ops_client.get("/healthz").status_code == 200


def test_gateway_logs_correlation_model_and_worker_ids_without_tokens(
    tmp_path: Path,
    worker_url: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging()
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.25)
    supervisor_app, _docker = make_supervisor(
        tmp_path,
        worker_url,
        startup_timeout_seconds=5.0,
        health_poll_interval_seconds=0.01,
    )
    with served_stack(tmp_path, supervisor_app, worker_url=worker_url) as (
        gateway_url,
        _ops_url,
    ):
        response = post_transcription(
            gateway_url,
            audio,
            request_id="gateway-supervisor-log-correlation",
        )
        assert response.status_code == 200, response.text

    captured = capsys.readouterr()
    records = [
        json.loads(line) for line in captured.out.splitlines() if line.startswith("{")
    ]
    completed = [
        record
        for record in records
        if record.get("event") == "request.completed"
        and record.get("request_id") == "gateway-supervisor-log-correlation"
    ]
    assert completed
    record = completed[-1]
    assert record["model_id"] == "fake-echo"
    assert record["worker_id"] == "asr-test-stack-fake-echo"
    assert record["status_code"] == 200
    assert API_KEY not in captured.out
    assert INTERNAL_TOKEN not in captured.out


def test_supervisor_client_maps_unavailable_errors_without_leaking_token() -> None:
    client = SupervisorClient(
        f"http://127.0.0.1:{free_port()}",
        internal_token=INTERNAL_TOKEN,
        request_timeout_seconds=0.5,
        health_timeout_seconds=0.5,
    )

    async def scenario() -> None:
        with pytest.raises(SupervisorUnavailable) as error:
            await client.ensure_worker("fake-echo", "req")
        assert INTERNAL_TOKEN not in str(error.value)
        health = await client.readiness()
        assert health.ready is False

    asyncio.run(scenario())
