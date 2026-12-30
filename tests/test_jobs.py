"""Durable asynchronous job API and worker lifecycle tests."""

from __future__ import annotations

import asyncio
import base64
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from asr_contracts import WorkerTranscribeRequest, WorkerTranscribeResponse
from asr_gateway import create_app
from asr_gateway.job_store import (
    InvalidJobTransition,
    JobNotFoundError,
    JobStatus,
    JobStore,
)
from asr_gateway.manifest import ModelEntry
from asr_gateway.supervisor_client import (
    ControlPlaneHealth,
    WorkerRoute,
    WorkerStartupFailed,
)
from asr_gateway.vad import SpeechRegion, VoiceActivityDetector
from asr_gateway.worker_client import WorkerClient, WorkerError
from asr_gateway.worker_router import StaticWorkerRouter
from tests.support import (
    API_KEY,
    GatewayFiles,
    RegionListDetector,
    WholeAudioSpeechDetector,
    control_fake_worker,
    fake_worker_last_request,
    fake_worker_state,
    generate_audio,
)
from tests.support import write_gateway_files as _write_gateway_files

SECOND_KEY = "sk-second-key"
SECOND_HEADERS = {"Authorization": f"Bearer {SECOND_KEY}"}


def write_gateway_files(
    root: Path,
    *,
    worker_url: str,
    api_keys: list[tuple[str, str] | dict[str, Any]] | None = None,
    **kwargs: Any,
) -> GatewayFiles:
    """Build gateway files with a high rate limit for job polling tests."""

    if api_keys is None:
        normalized_keys: list[tuple[str, str] | dict[str, Any]] = [
            {
                "label": "tests",
                "key": API_KEY,
                "rate_limit_per_minute": 100_000,
            }
        ]
    else:
        normalized_keys = []
        for entry in api_keys:
            if isinstance(entry, tuple):
                label, key = entry
                normalized_keys.append(
                    {
                        "label": label,
                        "key": key,
                        "rate_limit_per_minute": 100_000,
                    }
                )
            else:
                item = dict(entry)
                item.setdefault("rate_limit_per_minute", 100_000)
                normalized_keys.append(item)
    return _write_gateway_files(
        root, worker_url=worker_url, api_keys=normalized_keys, **kwargs
    )


class ManualClock:
    def __init__(self, now: float = 1_700_000_000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class CrashOnceWorkerClient:
    """Fail the first call like a dropped worker connection, then delegate."""

    def __init__(self, delegate: WorkerClient) -> None:
        self._delegate = delegate
        self.calls = 0

    async def transcribe(
        self,
        model: ModelEntry,
        request: WorkerTranscribeRequest,
        *,
        base_url: str | None = None,
    ) -> WorkerTranscribeResponse:
        self.calls += 1
        if self.calls == 1:
            raise WorkerError(
                "worker connection reset",
                code="worker_unavailable",
                retryable=True,
            )
        return await self._delegate.transcribe(model, request, base_url=base_url)


class ResponseLanguageWorkerClient:
    """Override response and chunk languages to exercise language precedence."""

    def __init__(
        self,
        delegate: WorkerClient,
        *,
        response_language: str | None,
        chunk_language: str | None,
    ) -> None:
        self._delegate = delegate
        self._response_language = response_language
        self._chunk_language = chunk_language

    async def transcribe(
        self,
        model: ModelEntry,
        request: WorkerTranscribeRequest,
        *,
        base_url: str | None = None,
    ) -> WorkerTranscribeResponse:
        result = await self._delegate.transcribe(model, request, base_url=base_url)
        return result.model_copy(
            update={
                "language": self._response_language,
                "chunks": [
                    chunk.model_copy(update={"language": self._chunk_language})
                    for chunk in result.chunks
                ],
            }
        )


class BlockingWorkerClient:
    """Block the first worker call until cancelled, then delegate later calls."""

    def __init__(self, delegate: WorkerClient) -> None:
        self._delegate = delegate
        self.calls = 0
        self.started = threading.Event()
        self.cancelled = threading.Event()

    async def transcribe(
        self,
        model: ModelEntry,
        request: WorkerTranscribeRequest,
        *,
        base_url: str | None = None,
    ) -> WorkerTranscribeResponse:
        self.calls += 1
        if self.calls == 1:
            self.started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.cancelled.set()
                raise
        return await self._delegate.transcribe(model, request, base_url=base_url)


class FailThenBlockWorkerClient:
    """Raise one retryable failure, then block during the retry call."""

    def __init__(self, delegate: WorkerClient) -> None:
        self._delegate = delegate
        self.calls = 0
        self.blocked = threading.Event()

    async def transcribe(
        self,
        model: ModelEntry,
        request: WorkerTranscribeRequest,
        *,
        base_url: str | None = None,
    ) -> WorkerTranscribeResponse:
        self.calls += 1
        if self.calls == 1:
            raise WorkerError(
                "transient worker outage",
                code="worker_unavailable",
                retryable=True,
            )
        if self.calls == 2:
            self.blocked.set()
            await asyncio.Event().wait()
        return await self._delegate.transcribe(model, request, base_url=base_url)


class BlockingDetector(WholeAudioSpeechDetector):
    """Block VAD until released, then return the whole clip as speech."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def detect(self, audio_path: Path) -> list[SpeechRegion]:
        self.entered.set()
        self.release.wait(timeout=5.0)
        return super().detect(audio_path)


class BlockingSecondProbe:
    """Let submission validation pass, then block job preparation until cancelled."""

    def __init__(self, duration: float) -> None:
        self._duration = duration
        self._lock = threading.Lock()
        self.calls = 0
        self.blocked = threading.Event()
        self.cancelled = threading.Event()

    def __call__(
        self,
        path: Path,
        *,
        should_cancel: Callable[[], bool] | None = None,
    ) -> float:
        with self._lock:
            self.calls += 1
            call = self.calls
        if call == 1:
            return self._duration
        self.blocked.set()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            if should_cancel is not None and should_cancel():
                self.cancelled.set()
                raise asyncio.CancelledError()
            time.sleep(0.01)
        raise AssertionError("blocked probe was not cancelled")


class ColdStartOnceRouter:
    """Raise a startup failure once, then delegate to the static worker route."""

    def __init__(self, delegate: StaticWorkerRouter) -> None:
        self._delegate = delegate
        self.acquire_calls = 0
        self.failures = 1

    async def acquire(self, model: ModelEntry, request_id: str) -> WorkerRoute:
        self.acquire_calls += 1
        if self.failures > 0:
            self.failures -= 1
            raise WorkerStartupFailed(
                "worker cold start timed out",
                code="worker_startup_timeout",
            )
        return await self._delegate.acquire(model, request_id)

    async def release(
        self, model: ModelEntry, route: WorkerRoute, request_id: str
    ) -> None:
        await self._delegate.release(model, route, request_id)

    async def control_plane_readiness(self) -> ControlPlaneHealth:
        return await self._delegate.control_plane_readiness()


def make_app(
    files: GatewayFiles,
    *,
    detector: VoiceActivityDetector | None = None,
    clock: Callable[[], float] | None = None,
) -> FastAPI:
    return create_app(
        files.config,
        files.secrets,
        vad_detector=detector if detector is not None else WholeAudioSpeechDetector(),
        clock=clock,
    )


def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 5.0,
    interval: float = 0.01,
    message: str = "condition not met",
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError(message)


def fetch_job(
    client: TestClient, headers: dict[str, str], job_id: str
) -> dict[str, Any]:
    response = client.get(f"/v1/jobs/{job_id}", headers=headers)
    assert response.status_code == 200, response.text
    payload = response.json()
    assert isinstance(payload, dict)
    return cast(dict[str, Any], payload)


def wait_for_job_predicate(
    client: TestClient,
    headers: dict[str, str],
    job_id: str,
    predicate: Callable[[dict[str, Any]], bool],
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = fetch_job(client, headers, job_id)
        if predicate(last):
            return last
        time.sleep(0.01)
    raise AssertionError(f"job condition not met; last state: {last}")


def wait_for_status(
    client: TestClient,
    headers: dict[str, str],
    job_id: str,
    status: str,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = fetch_job(client, headers, job_id)
        if last["status"] == status:
            return last
        if last["status"] in {"succeeded", "failed", "cancelled"}:
            raise AssertionError(
                f"job reached {last['status']!r} while waiting for {status!r}: {last}"
            )
        time.sleep(0.01)
    raise AssertionError(f"job did not reach {status!r}; last state: {last}")


def submit_multipart(
    client: TestClient,
    headers: dict[str, str],
    audio: Path,
    *,
    model: str = "fake-echo",
    language: str | None = None,
    adapter_options: str | None = None,
    filename: str | None = None,
) -> httpx.Response:
    data: dict[str, str] = {"model": model}
    if language is not None:
        data["language"] = language
    if adapter_options is not None:
        data["adapter_options"] = adapter_options
    return cast(
        httpx.Response,
        client.post(
            "/v1/jobs",
            headers=headers,
            files={
                "file": (
                    filename or audio.name,
                    audio.read_bytes(),
                    "audio/wav",
                )
            },
            data=data,
        ),
    )


def submit_json(
    client: TestClient,
    headers: dict[str, str],
    payload: dict[str, Any],
) -> httpx.Response:
    return cast(httpx.Response, client.post("/v1/jobs", headers=headers, json=payload))


def job_work_directory(files: GatewayFiles, job_id: str) -> Path:
    return files.state / "jobs" / job_id


def assert_state_audio_dirs_empty(files: GatewayFiles) -> None:
    for subdirectory in ("jobs", "requests"):
        root = files.state / subdirectory
        entries = list(root.iterdir()) if root.is_dir() else []
        assert entries == [], f"{subdirectory} not clean: {entries}"


@contextmanager
def run_media_server(
    clip_bytes: bytes, long_bytes: bytes
) -> Iterator[tuple[str, list[str]]]:
    requests: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            requests.append(self.path)
            if self.path == "/clip.wav":
                self._send(200, clip_bytes)
            elif self.path == "/long.wav":
                self._send(200, long_bytes)
            elif self.path == "/redirect":
                self._send(302, b"", {"Location": "/clip.wav"})
            elif self.path == "/redirect-external":
                port = int(cast(tuple[str, int], self.server.server_address)[1])
                self._send(
                    302,
                    b"",
                    {"Location": f"http://localhost:{port}/clip.wav"},
                )
            elif self.path == "/slow":
                time.sleep(0.4)
                self._send(200, clip_bytes)
            elif self.path == "/large":
                self._send(200, b"x" * 4096)
            else:
                self._send(404, b"missing")

        def _send(
            self,
            status: int,
            body: bytes,
            headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            for name, value in (headers or {}).items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            with suppress(BrokenPipeError, ConnectionResetError):
                self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    port = int(cast(tuple[str, int], server.server_address)[1])
    thread = threading.Thread(
        target=server.serve_forever, daemon=True, name="media-server"
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}", requests
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_multipart_job_success_returns_normalized_result_and_deletes_audio(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        retention_seconds=3600.0,
        chunk_max_seconds=1.0,
    )
    clock = ManualClock()
    detector = RegionListDetector([(0.0, 1.0), (1.5, 2.5), (3.0, 4.0)])
    audio = generate_audio(tmp_path / "clip.wav", seconds=4.0)

    with TestClient(make_app(files, detector=detector, clock=clock)) as client:
        response = submit_multipart(
            client,
            auth_headers,
            audio,
            language="fr",
            adapter_options='{"beam": 3}',
        )
        assert response.status_code == 202, response.text
        queued = response.json()
        job_id = queued["id"]
        assert isinstance(job_id, str)
        assert queued["object"] == "job"
        assert queued["status"] == "queued"
        assert queued["model"] == "fake-echo"
        assert queued["language"] == "fr"
        assert queued["adapter_options"] == {"beam": 3}
        assert queued["created_at"] == clock.now
        assert queued["updated_at"] == clock.now
        assert queued["started_at"] is None
        assert queued["finished_at"] is None
        assert queued["expires_at"] is None
        assert queued["result"] is None
        assert queued["error"] is None
        assert queued["progress"] == {"completed_chunks": 0, "total_chunks": 0}
        assert (files.state / "jobs.sqlite3").is_file()

        detail = wait_for_status(client, auth_headers, job_id, "succeeded")
        result = detail["result"]
        assert result["model"] == "fake-echo"
        assert result["language"] == "fr"
        assert result["chunk_count"] == 3
        assert result["duration_seconds"] == pytest.approx(4.0, abs=0.05)
        expected_texts = [
            "fake worker transcribed chunk-000 from 0.00s to 1.00s",
            "fake worker transcribed chunk-001 from 1.50s to 2.50s",
            "fake worker transcribed chunk-002 from 3.00s to 4.00s",
        ]
        assert result["text"] == " ".join(expected_texts)
        assert len(result["segments"]) == 3
        assert [segment["text"] for segment in result["segments"]] == expected_texts
        assert [segment["start"] for segment in result["segments"]] == pytest.approx(
            [0.0, 1.5, 3.0], abs=0.001
        )
        assert [segment["end"] for segment in result["segments"]] == pytest.approx(
            [1.0, 2.5, 4.0], abs=0.001
        )
        assert detail["error"] is None
        assert detail["progress"] == {"completed_chunks": 3, "total_chunks": 3}
        assert detail["completed_chunks"] == 3
        assert detail["total_chunks"] == 3
        assert detail["started_at"] == clock.now
        assert detail["finished_at"] == clock.now
        assert detail["expires_at"] == pytest.approx(clock.now + 3600.0)
        assert detail["duration_seconds"] == pytest.approx(4.0, abs=0.05)
        assert not job_work_directory(files, job_id).exists()
        assert_state_audio_dirs_empty(files)

    state = fake_worker_state(worker_url)
    assert state["request_count"] == 3
    assert state["started_count"] == 3
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert len(last_request["chunks"]) == 1
    assert last_request["chunks"][0]["id"] == "chunk-002"
    assert last_request["options"]["language"] == "fr"
    assert last_request["options"]["adapter_options"] == {"beam": 3}
    assert last_request["model"]["path"].endswith("fake-echo")


def test_job_with_no_speech_chunks_succeeds_with_empty_result(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    clock = ManualClock()
    detector = RegionListDetector([])
    audio = generate_audio(tmp_path / "silence.wav", seconds=1.0)

    with TestClient(make_app(files, detector=detector, clock=clock)) as client:
        response = submit_multipart(client, auth_headers, audio, language="en")
        assert response.status_code == 202, response.text
        job_id = response.json()["id"]
        detail = wait_for_status(client, auth_headers, job_id, "succeeded")
        assert detail["result"] == {
            "task": "transcribe",
            "text": "",
            "language": "en",
            "duration": pytest.approx(1.0, abs=0.05),
            "duration_seconds": pytest.approx(1.0, abs=0.05),
            "segments": [],
            "model": "fake-echo",
            "chunk_count": 0,
            "response_format": "json",
        }
        assert detail["progress"] == {"completed_chunks": 0, "total_chunks": 0}
        assert detail["completed_chunks"] == 0
        assert detail["total_chunks"] == 0
        assert not job_work_directory(files, job_id).exists()
        assert_state_audio_dirs_empty(files)

    assert fake_worker_state(worker_url)["started_count"] == 0


@pytest.mark.parametrize("payload_kind", ["audio_base64", "data_url", "nested_audio"])
def test_json_base64_ingestion_modes(
    payload_kind: str,
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    encoded = base64.b64encode(audio.read_bytes()).decode("ascii")
    if payload_kind == "audio_base64":
        payload: dict[str, Any] = {
            "model": "fake-echo",
            "audio_base64": encoded,
            "language": "fr",
        }
    elif payload_kind == "data_url":
        payload = {
            "model": "fake-echo",
            "audio": f"data:audio/wav;base64,{encoded}",
        }
    else:
        payload = {
            "model": "fake-echo",
            "audio": {"base64": encoded, "filename": "clip.wav"},
            "adapter_options": {"beam": 2},
        }

    with TestClient(make_app(files, clock=ManualClock())) as client:
        response = submit_json(client, auth_headers, payload)
        assert response.status_code == 202, response.text
        queued = response.json()
        assert queued["status"] == "queued"
        job_id = queued["id"]
        detail = wait_for_status(client, auth_headers, job_id, "succeeded")
        assert detail["result"]["chunk_count"] == 1
        assert "fake worker transcribed chunk-000" in detail["result"]["text"]
        assert detail["result"]["language"] == (
            "fr" if payload_kind == "audio_base64" else "en"
        )
        assert not job_work_directory(files, job_id).exists()
        assert_state_audio_dirs_empty(files)


def test_json_audio_errors_and_base64_limit(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        max_base64_bytes=512,
    )
    encoded_too_large = base64.b64encode(b"x" * 1024).decode("ascii")

    with TestClient(make_app(files)) as client:
        too_large = submit_json(
            client,
            auth_headers,
            {"model": "fake-echo", "audio_base64": encoded_too_large},
        )
        assert too_large.status_code == 413
        assert too_large.json()["error"]["code"] == "base64_too_large"
        assert too_large.json()["error"]["param"] == "audio_base64"

        invalid = submit_json(
            client,
            auth_headers,
            {"model": "fake-echo", "audio_base64": "not base64!!"},
        )
        assert invalid.status_code == 422
        assert invalid.json()["error"]["code"] == "invalid_base64"

        invalid_data_url = submit_json(
            client,
            auth_headers,
            {"model": "fake-echo", "audio": "data:audio/wav,not-base64"},
        )
        assert invalid_data_url.status_code == 422
        assert invalid_data_url.json()["error"]["code"] == "invalid_base64"

        ambiguous = submit_json(
            client,
            auth_headers,
            {
                "model": "fake-echo",
                "audio_base64": encoded_too_large,
                "url": "http://media.internal/clip.wav",
            },
        )
        assert ambiguous.status_code == 422
        assert ambiguous.json()["error"]["code"] == "ambiguous_audio"

        missing = submit_json(client, auth_headers, {"model": "fake-echo"})
        assert missing.status_code == 422
        assert missing.json()["error"]["code"] == "missing_audio"

        listing = client.get("/v1/jobs", headers=auth_headers)
        assert listing.status_code == 200
        assert listing.json()["data"] == []
        assert listing.json()["total"] == 0
        assert_state_audio_dirs_empty(files)


def test_url_ingestion_disabled_without_allowlist(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    clip = generate_audio(tmp_path / "source-clip.wav", seconds=0.5)
    long = generate_audio(tmp_path / "source-long.wav", seconds=3.0)

    with (
        run_media_server(clip.read_bytes(), long.read_bytes()) as (url, requests),
        TestClient(make_app(files)) as client,
    ):
            response = submit_json(
                client,
                auth_headers,
                {"model": "fake-echo", "url": f"{url}/clip.wav"},
            )
            assert response.status_code == 422
            assert response.json()["error"]["code"] == "url_fetch_disabled"
            assert response.json()["error"]["param"] == "url"
            assert client.get("/v1/jobs", headers=auth_headers).json()["data"] == []
            assert_state_audio_dirs_empty(files)
    assert requests == []


def test_url_ingestion_allowlist_and_rejections(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    clip = generate_audio(tmp_path / "source-clip.wav", seconds=0.5)
    long = generate_audio(tmp_path / "source-long.wav", seconds=3.0)
    with run_media_server(clip.read_bytes(), long.read_bytes()) as (url, requests):
        files = write_gateway_files(
            tmp_path,
            worker_url=worker_url,
            url_allowlist=[url],
        )
        port = int(url.rsplit(":", 1)[1])
        with TestClient(make_app(files)) as client:
            accepted = submit_json(
                client,
                auth_headers,
                {"model": "fake-echo", "url": f"{url}/clip.wav"},
            )
            assert accepted.status_code == 202, accepted.text
            job_id = accepted.json()["id"]
            detail = wait_for_status(client, auth_headers, job_id, "succeeded")
            assert "fake worker transcribed" in detail["result"]["text"]
            assert_state_audio_dirs_empty(files)
            assert requests == ["/clip.wav"]

            requests.clear()
            rejected_urls = [
                (f"http://127.0.0.1:{port + 1}/clip.wav", "url_not_allowed"),
                (f"http://localhost:{port}/clip.wav", "url_not_allowed"),
                (f"https://127.0.0.1:{port}/clip.wav", "url_not_allowed"),
                ("file:///etc/passwd", "url_not_allowed"),
                ("http://user:pass@127.0.0.1/clip.wav", "url_not_allowed"),
                ("http://[::1", "url_not_allowed"),
                (f"http://127.0.0.1:{port}/clip.wav\n", "url_not_allowed"),
            ]
            for bad_url, code in rejected_urls:
                response = submit_json(
                    client,
                    auth_headers,
                    {"model": "fake-echo", "url": bad_url},
                )
                assert response.status_code == 422, bad_url
                assert response.json()["error"]["code"] == code
            malformed_surrogate = cast(
                httpx.Response,
                client.post(
                    "/v1/jobs",
                    headers={
                        **auth_headers,
                        "Content-Type": "application/json",
                    },
                    content=(
                        b'{"model":"fake-echo","url":'
                        b'"http://127.0.0.1:1/clip.wav\\ud800"}'
                    ),
                ),
            )
            assert malformed_surrogate.status_code == 422
            assert (
                malformed_surrogate.json()["error"]["code"] == "url_not_allowed"
            )
            assert requests == []

            redirect = submit_json(
                client,
                auth_headers,
                {"model": "fake-echo", "url": f"{url}/redirect"},
            )
            assert redirect.status_code == 422
            assert redirect.json()["error"]["code"] == "url_redirect_not_allowed"
            assert requests == ["/redirect"]

            missing = submit_json(
                client,
                auth_headers,
                {"model": "fake-echo", "url": f"{url}/missing"},
            )
            assert missing.status_code == 422
            assert missing.json()["error"]["code"] == "url_fetch_failed"
            listing = client.get("/v1/jobs", headers=auth_headers).json()
            assert [item["id"] for item in listing["data"]] == [job_id]
            assert_state_audio_dirs_empty(files)


def test_url_ingestion_redirect_timeout_size_and_duration_caps(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    clip = generate_audio(tmp_path / "source-clip.wav", seconds=0.5)
    long = generate_audio(tmp_path / "source-long.wav", seconds=3.0)
    with run_media_server(clip.read_bytes(), long.read_bytes()) as (url, requests):
        redirect_files = write_gateway_files(
            tmp_path / "redirect",
            worker_url=worker_url,
            url_allowlist=[url],
            url_max_redirects=1,
        )
        with TestClient(make_app(redirect_files)) as client:
            accepted = submit_json(
                client,
                auth_headers,
                {"model": "fake-echo", "url": f"{url}/redirect"},
            )
            assert accepted.status_code == 202, accepted.text
            wait_for_status(client, auth_headers, accepted.json()["id"], "succeeded")
            blocked_external = submit_json(
                client,
                auth_headers,
                {"model": "fake-echo", "url": f"{url}/redirect-external"},
            )
            assert blocked_external.status_code == 422
            assert blocked_external.json()["error"]["code"] == "url_not_allowed"
            assert_state_audio_dirs_empty(redirect_files)

        timeout_files = write_gateway_files(
            tmp_path / "timeout",
            worker_url=worker_url,
            url_allowlist=[url],
            url_timeout_seconds=0.1,
        )
        with TestClient(make_app(timeout_files)) as client:
            timed_out = submit_json(
                client,
                auth_headers,
                {"model": "fake-echo", "url": f"{url}/slow"},
            )
            assert timed_out.status_code == 422
            assert timed_out.json()["error"]["code"] == "url_fetch_timeout"
            assert client.get("/v1/jobs", headers=auth_headers).json()["data"] == []
            assert_state_audio_dirs_empty(timeout_files)

        size_files = write_gateway_files(
            tmp_path / "size",
            worker_url=worker_url,
            url_allowlist=[url],
            max_upload_bytes=1024,
        )
        with TestClient(make_app(size_files)) as client:
            too_large = submit_json(
                client,
                auth_headers,
                {"model": "fake-echo", "url": f"{url}/large"},
            )
            assert too_large.status_code == 413
            assert too_large.json()["error"]["code"] == "url_too_large"
            assert client.get("/v1/jobs", headers=auth_headers).json()["data"] == []
            assert_state_audio_dirs_empty(size_files)

        duration_files = write_gateway_files(
            tmp_path / "duration",
            worker_url=worker_url,
            url_allowlist=[url],
            max_duration_seconds=1.0,
        )
        with TestClient(make_app(duration_files)) as client:
            too_long = submit_json(
                client,
                auth_headers,
                {"model": "fake-echo", "url": f"{url}/long.wav"},
            )
            assert too_long.status_code == 422
            assert too_long.json()["error"]["code"] == "duration_exceeded"
            assert too_long.json()["error"]["param"] == "url"
            assert client.get("/v1/jobs", headers=auth_headers).json()["data"] == []
            assert_state_audio_dirs_empty(duration_files)

    assert "/redirect" in requests
    assert "/redirect-external" in requests
    assert "/slow" in requests
    assert "/large" in requests
    assert "/long.wav" in requests


def test_job_submission_validates_model_permissions_language_and_capabilities(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        api_keys=[
            {"label": "tests", "key": API_KEY},
            {
                "label": "other",
                "key": SECOND_KEY,
                "allowed_models": ["other-model"],
            },
        ],
    )
    files.manifest.write_text(
        files.manifest.read_text(encoding="utf-8")
        + "\n[[models]]\n"
        'id = "other-model"\n'
        "enabled = false\n"
        'adapter = "fake"\n',
        encoding="utf-8",
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with TestClient(make_app(files)) as client:
        missing_model = cast(
            httpx.Response,
            client.post(
                "/v1/jobs",
                headers=auth_headers,
                files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
            ),
        )
        assert missing_model.status_code == 422
        assert missing_model.json()["error"]["code"] == "invalid_model"

        unknown_model = submit_multipart(
            client, auth_headers, audio, model="missing-model"
        )
        assert unknown_model.status_code == 404
        assert unknown_model.json()["error"]["code"] == "model_not_found"

        disallowed = submit_multipart(client, SECOND_HEADERS, audio)
        assert disallowed.status_code == 403
        assert disallowed.json()["error"]["code"] == "model_not_allowed"

        bad_language = submit_multipart(
            client, auth_headers, audio, language="de"
        )
        assert bad_language.status_code == 422
        assert bad_language.json()["error"]["code"] == "unsupported_language"

        bad_options = submit_multipart(
            client, auth_headers, audio, adapter_options="[1, 2]"
        )
        assert bad_options.status_code == 422
        assert bad_options.json()["error"]["code"] == "invalid_adapter_options"

        missing_file = cast(
            httpx.Response,
            client.post(
                "/v1/jobs",
                headers=auth_headers,
                files={"model": (None, "fake-echo")},
            ),
        )
        assert missing_file.status_code == 422
        assert missing_file.json()["error"]["code"] == "missing_file"

        unsupported_media = cast(
            httpx.Response,
            client.post(
                "/v1/jobs",
                headers=auth_headers,
                data={"model": "fake-echo"},
            ),
        )
        assert unsupported_media.status_code == 415
        assert (
            unsupported_media.json()["error"]["code"] == "unsupported_media_type"
        )

        bad_content_type = cast(
            httpx.Response,
            client.post(
                "/v1/jobs",
                headers={**auth_headers, "Content-Type": "text/plain"},
                content=b"{}",
            ),
        )
        assert bad_content_type.status_code == 415
        assert bad_content_type.json()["error"]["code"] == "unsupported_media_type"

        bad_json = cast(
            httpx.Response,
            client.post(
                "/v1/jobs",
                headers={**auth_headers, "Content-Type": "application/json"},
                content=b"{not json",
            ),
        )
        assert bad_json.status_code == 422
        assert bad_json.json()["error"]["code"] == "invalid_request"

        assert client.get("/v1/jobs", headers=auth_headers).json()["data"] == []
        assert_state_audio_dirs_empty(files)

    capability_files = write_gateway_files(
        tmp_path / "capabilities",
        worker_url=worker_url,
        capabilities={"segments": False},
    )
    with TestClient(make_app(capability_files)) as client:
        unsupported = submit_multipart(client, auth_headers, audio)
        assert unsupported.status_code == 422
        assert unsupported.json()["error"]["code"] == "unsupported_capability"
        assert client.get("/v1/jobs", headers=auth_headers).json()["data"] == []
        assert_state_audio_dirs_empty(capability_files)


def test_job_submission_enforces_upload_duration_and_audio_validation(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    upload_files = write_gateway_files(
        tmp_path / "upload",
        worker_url=worker_url,
        max_upload_bytes=4096,
    )
    large = tmp_path / "large.wav"
    large.write_bytes(b"x" * 8192)
    with TestClient(make_app(upload_files)) as client:
        response = submit_multipart(client, auth_headers, large)
        assert response.status_code == 413
        assert response.json()["error"]["code"] == "file_too_large"
        assert response.json()["error"]["param"] == "file"
        assert client.get("/v1/jobs", headers=auth_headers).json()["data"] == []
        assert_state_audio_dirs_empty(upload_files)

    limits_files = write_gateway_files(
        tmp_path / "limits",
        worker_url=worker_url,
        max_duration_seconds=1.0,
    )
    long_audio = generate_audio(tmp_path / "long.wav", seconds=2.0)
    notes = tmp_path / "notes.txt"
    notes.write_bytes(b"this is not audio")
    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with TestClient(make_app(limits_files)) as client:
        too_long = submit_multipart(client, auth_headers, long_audio)
        assert too_long.status_code == 422
        assert too_long.json()["error"]["code"] == "duration_exceeded"
        assert too_long.json()["error"]["param"] == "file"

        unsupported = submit_multipart(client, auth_headers, notes)
        assert unsupported.status_code == 415
        assert unsupported.json()["error"]["code"] == "unsupported_audio_format"

        empty_response = submit_multipart(client, auth_headers, empty)
        assert empty_response.status_code == 422
        assert empty_response.json()["error"]["code"] == "empty_file"

        assert client.get("/v1/jobs", headers=auth_headers).json()["data"] == []
        assert_state_audio_dirs_empty(limits_files)


def test_job_listing_ownership_filters_pagination_and_delete(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        api_keys=[("tests", API_KEY), ("second", SECOND_KEY)],
    )
    clock = ManualClock()
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with TestClient(make_app(files, clock=clock)) as client:
        first = submit_multipart(client, auth_headers, audio)
        assert first.status_code == 202
        first_id = first.json()["id"]
        wait_for_status(client, auth_headers, first_id, "succeeded")

        clock.advance(10.0)
        second = submit_multipart(client, auth_headers, audio)
        assert second.status_code == 202
        second_id = second.json()["id"]
        wait_for_status(client, auth_headers, second_id, "succeeded")

        clock.advance(10.0)
        third = submit_multipart(client, SECOND_HEADERS, audio)
        assert third.status_code == 202
        third_id = third.json()["id"]
        wait_for_status(client, SECOND_HEADERS, third_id, "succeeded")

        listing = client.get("/v1/jobs", headers=auth_headers)
        assert listing.status_code == 200
        body = listing.json()
        assert body["object"] == "list"
        assert body["total"] == 2
        assert body["limit"] == 20
        assert body["offset"] == 0
        assert body["has_more"] is False
        assert [item["id"] for item in body["data"]] == [second_id, first_id]
        assert body["data"][0]["result"]["text"]

        other_listing = client.get("/v1/jobs", headers=SECOND_HEADERS).json()
        assert [item["id"] for item in other_listing["data"]] == [third_id]

        page = client.get(
            "/v1/jobs", headers=auth_headers, params={"limit": 1, "offset": 0}
        ).json()
        assert [item["id"] for item in page["data"]] == [second_id]
        assert page["total"] == 2
        assert page["has_more"] is True
        second_page = client.get(
            "/v1/jobs", headers=auth_headers, params={"limit": 1, "offset": 1}
        ).json()
        assert [item["id"] for item in second_page["data"]] == [first_id]
        assert second_page["has_more"] is False

        succeeded = client.get(
            "/v1/jobs", headers=auth_headers, params={"status": "SUCCEEDED"}
        ).json()
        assert [item["id"] for item in succeeded["data"]] == [second_id, first_id]
        failed = client.get(
            "/v1/jobs", headers=auth_headers, params={"status": "failed"}
        ).json()
        assert failed["data"] == []
        invalid_status = client.get(
            "/v1/jobs", headers=auth_headers, params={"status": "bogus"}
        )
        assert invalid_status.status_code == 422
        assert invalid_status.json()["error"]["code"] == "invalid_status"
        by_model = client.get(
            "/v1/jobs", headers=auth_headers, params={"model": "fake-echo"}
        )
        assert by_model.status_code == 200, by_model.text
        assert [item["id"] for item in by_model.json()["data"]] == [second_id, first_id]
        other_model = client.get(
            "/v1/jobs", headers=auth_headers, params={"model": "other"}
        ).json()
        assert other_model["data"] == []

        hidden = client.get(f"/v1/jobs/{second_id}", headers=SECOND_HEADERS)
        assert hidden.status_code == 404
        assert hidden.json()["error"]["code"] == "job_not_found"
        hidden_cancel = client.post(
            f"/v1/jobs/{second_id}/cancel", headers=SECOND_HEADERS
        )
        assert hidden_cancel.status_code == 404
        hidden_delete = client.delete(
            f"/v1/jobs/{second_id}", headers=SECOND_HEADERS
        )
        assert hidden_delete.status_code == 404
        assert fetch_job(client, auth_headers, second_id)["status"] == "succeeded"

        deleted = client.delete(f"/v1/jobs/{first_id}", headers=auth_headers)
        assert deleted.status_code == 204
        assert deleted.content == b""
        gone = client.get(f"/v1/jobs/{first_id}", headers=auth_headers)
        assert gone.status_code == 404
        remaining = client.get("/v1/jobs", headers=auth_headers).json()
        assert [item["id"] for item in remaining["data"]] == [second_id]
        assert remaining["total"] == 1


def test_cancel_queued_job_prevents_dispatch_and_terminal_cancel_is_unchanged(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    control_fake_worker(worker_url, delay_seconds=0.5)

    with TestClient(make_app(files)) as client:
        running_response = submit_multipart(client, auth_headers, audio)
        assert running_response.status_code == 202
        running_id = running_response.json()["id"]
        wait_until(
            lambda: (
                fetch_job(client, auth_headers, running_id)["status"] == "running"
                and fake_worker_state(worker_url)["in_flight"] >= 1
            ),
            message="first job did not start on the worker",
        )

        queued_response = submit_multipart(client, auth_headers, audio)
        assert queued_response.status_code == 202
        queued = queued_response.json()
        queued_id = queued["id"]
        assert queued["status"] == "queued"

        cancelled = client.post(
            f"/v1/jobs/{queued_id}/cancel", headers=auth_headers
        )
        assert cancelled.status_code == 200
        cancelled_job = cancelled.json()
        assert cancelled_job["status"] == "cancelled"
        assert cancelled_job["cancel_requested"] is True
        assert cancelled_job["finished_at"] == cancelled_job["updated_at"]
        assert cancelled_job["expires_at"] is not None
        assert not job_work_directory(files, queued_id).exists()

        finished = wait_for_status(client, auth_headers, running_id, "succeeded")
        state = fake_worker_state(worker_url)
        assert state["started_count"] == 1
        assert state["request_count"] == 1
        assert fetch_job(client, auth_headers, queued_id)["result"] is None

        repeated = client.post(
            f"/v1/jobs/{running_id}/cancel", headers=auth_headers
        )
        assert repeated.status_code == 200
        unchanged = repeated.json()
        assert unchanged["status"] == "succeeded"
        assert unchanged["result"] == finished["result"]
        assert unchanged["finished_at"] == finished["finished_at"]
        assert unchanged["updated_at"] == finished["updated_at"]

        cancelled_again = client.post(
            f"/v1/jobs/{queued_id}/cancel", headers=auth_headers
        )
        assert cancelled_again.status_code == 200
        assert cancelled_again.json()["status"] == "cancelled"
        assert cancelled_again.json()["finished_at"] == cancelled_job["finished_at"]
        assert_state_audio_dirs_empty(files)


def test_cancel_running_job_finishes_current_chunk_and_stops_before_next(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        chunk_max_seconds=1.0,
        retention_seconds=120.0,
    )
    detector = RegionListDetector([(0.0, 1.0), (1.5, 2.5), (3.0, 4.0)])
    audio = generate_audio(tmp_path / "clip.wav", seconds=4.0)
    control_fake_worker(worker_url, delay_seconds=0.5)

    with TestClient(make_app(files, detector=detector, clock=ManualClock(500.0))) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        wait_until(
            lambda: (
                fetch_job(client, auth_headers, job_id)["status"] == "running"
                and fetch_job(client, auth_headers, job_id)["total_chunks"] == 3
                and fake_worker_state(worker_url)["in_flight"] >= 1
            ),
            message="job did not start its first chunk",
        )

        cancel_response = client.post(
            f"/v1/jobs/{job_id}/cancel", headers=auth_headers
        )
        assert cancel_response.status_code == 200
        assert cancel_response.json()["status"] == "running"
        assert cancel_response.json()["cancel_requested"] is True

        cancelled = wait_for_status(client, auth_headers, job_id, "cancelled")
        assert cancelled["cancel_requested"] is True
        assert cancelled["result"] is None
        assert cancelled["error"] is None
        assert cancelled["progress"] == {"completed_chunks": 1, "total_chunks": 3}
        assert cancelled["finished_at"] == 500.0
        assert cancelled["expires_at"] == 620.0
        state = fake_worker_state(worker_url)
        assert state["started_count"] == 1
        assert state["request_count"] == 1
        assert not job_work_directory(files, job_id).exists()
        assert_state_audio_dirs_empty(files)


def test_delete_active_job_cancels_work_and_removes_audio_and_record(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        chunk_max_seconds=0.5,
    )
    detector = RegionListDetector([(0.0, 0.5), (0.5, 1.0)])
    audio = generate_audio(tmp_path / "clip.wav", seconds=1.0)
    control_fake_worker(worker_url, delay_seconds=0.5)

    with TestClient(make_app(files, detector=detector)) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        wait_until(
            lambda: (
                fetch_job(client, auth_headers, job_id)["status"] == "running"
                and fetch_job(client, auth_headers, job_id)["total_chunks"] == 2
                and fake_worker_state(worker_url)["in_flight"] >= 1
            ),
            message="job did not start on the worker",
        )

        deleted = client.delete(f"/v1/jobs/{job_id}", headers=auth_headers)
        assert deleted.status_code == 204
        assert client.get(f"/v1/jobs/{job_id}", headers=auth_headers).status_code == 404
        assert not job_work_directory(files, job_id).exists()

        wait_until(
            lambda: fake_worker_state(worker_url)["in_flight"] == 0,
            message="worker call did not finish after delete",
        )
        time.sleep(0.1)
        assert fake_worker_state(worker_url)["started_count"] == 1
        assert client.get("/v1/jobs", headers=auth_headers).json()["data"] == []
        assert not job_work_directory(files, job_id).exists()
        assert_state_audio_dirs_empty(files)


def test_delete_during_chunk_planning_waits_and_removes_directory(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    detector = BlockingDetector()
    app = make_app(files, detector=detector)

    with TestClient(app) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        assert detector.entered.wait(timeout=5.0)

        release_timer = threading.Timer(0.15, detector.release.set)
        release_timer.start()
        try:
            deleted = client.delete(
                f"/v1/jobs/{job_id}", headers=auth_headers
            )
        finally:
            release_timer.cancel()
            detector.release.set()
        assert deleted.status_code == 204
        assert not job_work_directory(files, job_id).exists()
        time.sleep(0.1)
        assert not job_work_directory(files, job_id).exists()
        assert (
            client.get(f"/v1/jobs/{job_id}", headers=auth_headers).status_code
            == 404
        )
        assert_state_audio_dirs_empty(files)


def test_shutdown_during_audio_preparation_preserves_upload_for_restart(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    probe = BlockingSecondProbe(0.5)
    with monkeypatch.context() as patch:
        patch.setattr("asr_gateway.ingest.probe_duration", probe)
        with TestClient(make_app(files)) as client:
            response = submit_multipart(client, auth_headers, audio)
            assert response.status_code == 202
            job_id = response.json()["id"]
            assert probe.blocked.wait(timeout=5.0)

    assert probe.cancelled.is_set()
    store = JobStore(files.state / "jobs.sqlite3")
    try:
        interrupted = store.get_job(job_id)
        assert interrupted is not None
        assert interrupted.status is JobStatus.RUNNING
        assert interrupted.normalized_path is None
        assert interrupted.upload_path is not None
        assert Path(interrupted.upload_path).is_file()
        assert job_work_directory(files, job_id).is_dir()
    finally:
        store.close()

    with TestClient(make_app(files)) as client:
        detail = wait_for_status(client, auth_headers, job_id, "succeeded")
        assert "fake worker transcribed chunk-000" in detail["result"]["text"]
        assert not job_work_directory(files, job_id).exists()
        assert_state_audio_dirs_empty(files)


def test_restart_recovers_running_and_preserves_queued_jobs(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        chunk_max_seconds=0.5,
    )
    detector = RegionListDetector([(0.0, 0.5), (0.5, 1.0)])
    audio = generate_audio(tmp_path / "clip.wav", seconds=1.0)
    control_fake_worker(worker_url, delay_seconds=1.0)

    with TestClient(make_app(files, detector=detector)) as client:
        first_response = submit_multipart(client, auth_headers, audio)
        assert first_response.status_code == 202
        first_id = first_response.json()["id"]
        wait_until(
            lambda: (
                fetch_job(client, auth_headers, first_id)["status"] == "running"
                and fetch_job(client, auth_headers, first_id)["completed_chunks"] == 1
                and fake_worker_state(worker_url)["started_count"] >= 2
            ),
            message="first job did not reach the second chunk",
        )
        second_response = submit_multipart(client, auth_headers, audio)
        assert second_response.status_code == 202
        second_id = second_response.json()["id"]
        assert second_response.json()["status"] == "queued"

    wait_until(
        lambda: fake_worker_state(worker_url)["in_flight"] == 0,
        timeout=4.0,
        message="interrupted worker call did not finish",
    )
    store = JobStore(files.state / "jobs.sqlite3")
    try:
        persisted_first = store.get_job(first_id)
        persisted_second = store.get_job(second_id)
        assert persisted_first is not None
        assert persisted_first.status is JobStatus.RUNNING
        assert persisted_first.completed_chunks == 1
        assert persisted_first.total_chunks == 2
        assert persisted_second is not None
        assert persisted_second.status is JobStatus.QUEUED
        assert job_work_directory(files, first_id).is_dir()
        assert job_work_directory(files, second_id).is_dir()
    finally:
        store.close()

    control_fake_worker(worker_url, delay_seconds=0.0)
    with TestClient(make_app(files, detector=detector)) as client:
        first_done = wait_for_status(client, auth_headers, first_id, "succeeded")
        second_done = wait_for_status(client, auth_headers, second_id, "succeeded")
        assert first_done["result"]["chunk_count"] == 2
        assert [seg["text"] for seg in first_done["result"]["segments"]] == [
            "fake worker transcribed chunk-000 from 0.00s to 0.50s",
            "fake worker transcribed chunk-001 from 0.50s to 1.00s",
        ]
        assert second_done["result"]["chunk_count"] == 2
        assert not job_work_directory(files, first_id).exists()
        assert not job_work_directory(files, second_id).exists()
        assert_state_audio_dirs_empty(files)

    state = fake_worker_state(worker_url)
    # Two starts before shutdown (including the interrupted chunk), then the
    # resumed chunk and both queued chunks after restart.
    assert state["started_count"] == 5
    assert state["request_count"] == 5


def test_worker_response_language_takes_precedence_over_chunk_language(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    app = make_app(files)
    delegate = cast(WorkerClient, app.state.worker_client)
    cast(Any, app.state.job_manager)._worker_client = (
        ResponseLanguageWorkerClient(
            delegate,
            response_language="es",
            chunk_language="fr",
        )
    )

    with TestClient(app) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        detail = wait_for_status(
            client, auth_headers, response.json()["id"], "succeeded"
        )
        assert detail["result"]["language"] == "es"


def test_worker_crash_retries_failed_chunk_once(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    app = make_app(files)
    delegate = cast(WorkerClient, app.state.worker_client)
    crash_client = CrashOnceWorkerClient(delegate)
    cast(Any, app.state.job_manager)._worker_client = crash_client

    with TestClient(app) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        detail = wait_for_status(client, auth_headers, job_id, "succeeded")
        assert "fake worker transcribed chunk-000" in detail["result"]["text"]
        assert_state_audio_dirs_empty(files)

    assert crash_client.calls == 2
    state = fake_worker_state(worker_url)
    assert state["started_count"] == 1
    assert state["request_count"] == 1


def test_restart_after_retryable_failure_preserves_retry_budget(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    first_app = make_app(files)
    delegate = cast(WorkerClient, first_app.state.worker_client)
    blocking_client = FailThenBlockWorkerClient(delegate)
    cast(Any, first_app.state.job_manager)._worker_client = blocking_client

    with TestClient(first_app) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        assert blocking_client.blocked.wait(timeout=5.0)

    store = JobStore(files.state / "jobs.sqlite3")
    try:
        interrupted = store.get_job(job_id)
        assert interrupted is not None
        assert interrupted.status is JobStatus.RUNNING
        chunks = store.get_chunks(job_id)
        assert len(chunks) == 1
        assert chunks[0].attempts == 2
        assert chunks[0].retryable_failures == 1
    finally:
        store.close()

    with TestClient(make_app(files)) as client:
        detail = wait_for_status(client, auth_headers, job_id, "succeeded")
        assert "fake worker transcribed chunk-000" in detail["result"]["text"]
        assert_state_audio_dirs_empty(files)

    state = fake_worker_state(worker_url)
    assert state["started_count"] == 1
    assert state["request_count"] == 1


def test_delete_active_job_aborts_worker_call_and_releases_next_job(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    app = make_app(files)
    delegate = cast(WorkerClient, app.state.worker_client)
    blocking_client = BlockingWorkerClient(delegate)
    cast(Any, app.state.job_manager)._worker_client = blocking_client

    with TestClient(app) as client:
        first = submit_multipart(client, auth_headers, audio)
        assert first.status_code == 202
        first_id = first.json()["id"]
        assert blocking_client.started.wait(timeout=5.0)

        second = submit_multipart(client, auth_headers, audio)
        assert second.status_code == 202
        second_id = second.json()["id"]

        deleted = client.delete(f"/v1/jobs/{first_id}", headers=auth_headers)
        assert deleted.status_code == 204
        assert blocking_client.cancelled.is_set()
        assert (
            client.get(f"/v1/jobs/{first_id}", headers=auth_headers).status_code
            == 404
        )
        assert not job_work_directory(files, first_id).exists()

        detail = wait_for_status(client, auth_headers, second_id, "succeeded")
        assert "fake worker transcribed chunk-000" in detail["result"]["text"]
        assert_state_audio_dirs_empty(files)

    assert blocking_client.calls == 2


def test_infrastructure_failure_retries_chunk_once_then_succeeds(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    control_fake_worker(
        worker_url,
        fail_next=1,
        failure_status=503,
        failure_message="transient worker outage",
    )

    with TestClient(make_app(files)) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        detail = wait_for_status(client, auth_headers, job_id, "succeeded")
        assert "fake worker transcribed chunk-000" in detail["result"]["text"]
        assert_state_audio_dirs_empty(files)

    state = fake_worker_state(worker_url)
    assert state["started_count"] == 2
    assert state["request_count"] == 1


def test_exhausted_infrastructure_retry_fails_job(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    control_fake_worker(
        worker_url,
        fail_next=2,
        failure_status=503,
        failure_message="persistent worker outage",
    )

    with TestClient(make_app(files)) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        detail = wait_for_status(client, auth_headers, job_id, "failed")
        assert detail["result"] is None
        assert detail["error"] == {
            "code": "worker_failure",
            "message": "persistent worker outage",
        }
        assert detail["finished_at"] is not None
        assert detail["expires_at"] is not None
        assert not job_work_directory(files, job_id).exists()
        assert_state_audio_dirs_empty(files)

    state = fake_worker_state(worker_url)
    assert state["started_count"] == 2
    assert state["request_count"] == 0


def test_deterministic_worker_error_fails_without_retry(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    control_fake_worker(
        worker_url,
        fail_next=1,
        failure_status=422,
        failure_message="worker rejected this chunk",
    )

    with TestClient(make_app(files)) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        detail = wait_for_status(client, auth_headers, job_id, "failed")
        assert detail["error"] == {
            "code": "invalid_request",
            "message": "worker rejected this chunk",
        }
        assert not job_work_directory(files, job_id).exists()

    assert fake_worker_state(worker_url)["started_count"] == 1


def test_cold_start_failure_retries_chunk_once(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    app = make_app(files)
    router = ColdStartOnceRouter(StaticWorkerRouter())
    cast(Any, app.state.job_manager)._worker_router = router

    with TestClient(app) as client:
        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        detail = wait_for_status(client, auth_headers, job_id, "succeeded")
        assert detail["result"]["chunk_count"] == 1

    assert router.acquire_calls == 2
    assert fake_worker_state(worker_url)["request_count"] == 1


def test_terminal_jobs_expire_after_retention_with_injectable_clock(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        retention_seconds=100.0,
        cleanup_interval_seconds=0.05,
    )
    clock = ManualClock(1000.0)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    control_fake_worker(
        worker_url,
        fail_next=1,
        failure_status=422,
        failure_message="deterministic failure",
    )

    with TestClient(make_app(files, clock=clock)) as client:
        failed_response = submit_multipart(client, auth_headers, audio)
        assert failed_response.status_code == 202
        failed_id = failed_response.json()["id"]
        assert wait_for_status(client, auth_headers, failed_id, "failed")[
            "expires_at"
        ] == 1100.0

        control_fake_worker(worker_url, delay_seconds=0.5)
        succeeded_response = submit_multipart(client, auth_headers, audio)
        assert succeeded_response.status_code == 202
        succeeded_id = succeeded_response.json()["id"]
        wait_until(
            lambda: (
                fetch_job(client, auth_headers, succeeded_id)["status"] == "running"
                and fake_worker_state(worker_url)["in_flight"] >= 1
            ),
            message="second job did not start",
        )
        cancelled_response = submit_multipart(client, auth_headers, audio)
        assert cancelled_response.status_code == 202
        cancelled_id = cancelled_response.json()["id"]
        cancelled = client.post(
            f"/v1/jobs/{cancelled_id}/cancel", headers=auth_headers
        )
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"
        assert cancelled.json()["expires_at"] == 1100.0

        succeeded = wait_for_status(client, auth_headers, succeeded_id, "succeeded")
        assert succeeded["expires_at"] == 1100.0

        clock.advance(50.0)
        time.sleep(0.15)
        for job_id in (failed_id, succeeded_id, cancelled_id):
            assert (
                client.get(f"/v1/jobs/{job_id}", headers=auth_headers).status_code
                == 200
            )

        clock.advance(60.0)
        wait_until(
            lambda: all(
                client.get(f"/v1/jobs/{job_id}", headers=auth_headers).status_code
                == 404
                for job_id in (failed_id, succeeded_id, cancelled_id)
            ),
            timeout=3.0,
            message="expired jobs were not purged by periodic cleanup",
        )
        listing = client.get("/v1/jobs", headers=auth_headers).json()
        assert listing["data"] == []
        assert listing["total"] == 0
        assert_state_audio_dirs_empty(files)


def test_startup_and_periodic_cleanup_remove_orphans_and_stale_uploads(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        cleanup_interval_seconds=0.05,
    )
    app = make_app(files)
    startup_orphan_job = files.state / "jobs" / "orphan-startup"
    startup_orphan_request = files.state / "requests" / "stale-startup"
    startup_orphan_job.mkdir(parents=True)
    (startup_orphan_job / "upload.wav").write_bytes(b"orphan")
    startup_orphan_request.mkdir(parents=True)
    (startup_orphan_request / "upload.wav").write_bytes(b"stale")
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    control_fake_worker(worker_url, delay_seconds=1.0)

    with TestClient(app) as client:
        assert not startup_orphan_job.exists()
        assert not startup_orphan_request.exists()

        response = submit_multipart(client, auth_headers, audio)
        assert response.status_code == 202
        job_id = response.json()["id"]
        wait_until(
            lambda: (
                fetch_job(client, auth_headers, job_id)["status"] == "running"
                and fake_worker_state(worker_url)["in_flight"] >= 1
            ),
            message="job did not start",
        )
        active_directory = job_work_directory(files, job_id)
        assert active_directory.is_dir()

        periodic_orphan_job = files.state / "jobs" / "orphan-periodic"
        periodic_orphan_request = files.state / "requests" / "stale-periodic"
        periodic_orphan_job.mkdir(parents=True)
        (periodic_orphan_job / "audio.wav").write_bytes(b"orphan")
        periodic_orphan_request.mkdir(parents=True)
        (periodic_orphan_request / "upload.wav").write_bytes(b"stale")
        wait_until(
            lambda: (
                not periodic_orphan_job.exists()
                and not periodic_orphan_request.exists()
            ),
            timeout=3.0,
            message="periodic cleanup did not remove orphans",
        )
        assert active_directory.is_dir()

        wait_for_status(client, auth_headers, job_id, "succeeded")
        assert not active_directory.exists()
        assert_state_audio_dirs_empty(files)


def test_job_store_migrations_state_machine_ownership_recovery_and_expiration(
    tmp_path: Path,
) -> None:
    store = JobStore(tmp_path / "jobs.sqlite3")
    assert store.schema_version() == 4
    upload = tmp_path / "upload.wav"
    upload.write_bytes(b"data")

    job = store.create_job(
        job_id="job-a",
        owner="a",
        model="fake-echo",
        language="en",
        adapter_options={"beam": 2},
        created_at=10.0,
        upload_path=str(upload),
        request_id="origin-request-a",
    )
    assert job.status is JobStatus.QUEUED
    assert job.request_id == "origin-request-a"
    assert job.adapter_options == {"beam": 2}
    assert job.completed_chunks == 0
    assert job.total_chunks == 0

    with pytest.raises(InvalidJobTransition):
        store.transition("job-a", JobStatus.SUCCEEDED, now=11.0)
    with pytest.raises(JobNotFoundError):
        store.transition("missing", JobStatus.RUNNING, now=11.0)

    running = store.transition("job-a", JobStatus.RUNNING, now=12.0)
    assert running.status is JobStatus.RUNNING
    assert running.started_at == 12.0
    assert running.updated_at == 12.0

    failed = store.transition(
        "job-a",
        JobStatus.FAILED,
        now=13.0,
        error_code="worker_failure",
        error_message="boom",
        expires_at=113.0,
    )
    assert failed.status is JobStatus.FAILED
    assert failed.finished_at == 13.0
    assert failed.expires_at == 113.0
    assert failed.error_code == "worker_failure"
    assert failed.error_message == "boom"
    assert failed.upload_path is None
    assert failed.normalized_path is None
    with pytest.raises(InvalidJobTransition):
        store.transition("job-a", JobStatus.CANCELLED, now=14.0)

    store.create_job(
        job_id="job-b",
        owner="b",
        model="fake-echo",
        language=None,
        adapter_options={},
        created_at=20.0,
        upload_path=str(upload),
    )
    store.create_job(
        job_id="job-c",
        owner="a",
        model="fake-echo",
        language=None,
        adapter_options={},
        created_at=30.0,
        upload_path=str(upload),
        request_id="origin-request-c",
    )
    store.transition("job-c", JobStatus.RUNNING, now=31.0)
    recovered = store.recover_interrupted_jobs(now=40.0)
    assert recovered == ["job-c"]
    recovered_job = store.get_job("job-c")
    assert recovered_job is not None
    assert recovered_job.status is JobStatus.QUEUED
    assert recovered_job.started_at == 31.0
    job_b = store.get_job("job-b")
    assert job_b is not None
    assert job_b.status is JobStatus.QUEUED

    owner_jobs, total = store.list_jobs(owner="a")
    assert [item.id for item in owner_jobs] == ["job-c", "job-a"]
    assert total == 2
    assert store.delete_job("job-a", owner="b") is None
    deleted = store.delete_job("job-a", owner="a")
    assert deleted is not None
    assert deleted.id == "job-a"
    assert store.get_job("job-a") is None

    queued_cancel = store.cancel_job(
        "job-b", owner="b", now=50.0, retention_seconds=100.0
    )
    assert queued_cancel is not None
    assert queued_cancel.action == "queued_cancelled"
    assert queued_cancel.job.status is JobStatus.CANCELLED
    assert queued_cancel.job.cancel_requested is True
    assert queued_cancel.job.finished_at == 50.0
    assert queued_cancel.job.expires_at == 150.0
    assert queued_cancel.job.upload_path is None
    assert queued_cancel.job.normalized_path is None

    terminal_cancel = store.cancel_job(
        "job-b", owner="b", now=60.0, retention_seconds=100.0
    )
    assert terminal_cancel is not None
    assert terminal_cancel.action == "unchanged"
    assert terminal_cancel.job.updated_at == 50.0
    assert terminal_cancel.job.finished_at == 50.0
    assert store.cancel_job("job-b", owner="a", now=60.0, retention_seconds=100.0) is (
        None
    )

    assert store.delete_expired(149.0, retention_seconds=100.0) == []
    assert store.delete_expired(150.0, retention_seconds=100.0) == ["job-b"]
    assert store.get_job("job-b") is None
    assert store.get_job("job-c") is not None
    store.close()

    reopened = JobStore(tmp_path / "jobs.sqlite3")
    assert reopened.schema_version() == 4
    persisted = reopened.get_job("job-c")
    assert persisted is not None
    assert persisted.status is JobStatus.QUEUED
    assert persisted.request_id == "origin-request-c"
    reopened.close()


def test_job_store_health_reports_lost_database_after_file_removal(
    tmp_path: Path,
) -> None:
    path = tmp_path / "jobs.sqlite3"
    store = JobStore(path)
    assert store.health() is True
    assert not path.exists()
    assert store.schema_version() == 4
    assert store.health() is True
    assert path.is_file()

    path.unlink()
    assert store.health() is False
    assert store.health() is False
    store.close()
