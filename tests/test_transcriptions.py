from __future__ import annotations

import re
from pathlib import Path
from typing import cast

import httpx
import pytest
from fastapi.testclient import TestClient

from asr_gateway import create_app
from tests.support import (
    GatewayFiles,
    assert_no_files,
    control_fake_worker,
    fake_worker_last_request,
    fake_worker_state,
    generate_audio,
    write_gateway_files,
)


def post_audio(
    client: TestClient,
    headers: dict[str, str],
    audio: Path,
    *,
    model: str = "fake-echo",
    response_format: str | None = None,
    language: str | None = None,
    content_type: str = "application/octet-stream",
) -> httpx.Response:
    data = {"model": model}
    if response_format is not None:
        data["response_format"] = response_format
    if language is not None:
        data["language"] = language
    return cast(
        httpx.Response,
        client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": (audio.name, audio.read_bytes(), content_type)},
            data=data,
        ),
    )


def test_text_response_format(
    client: TestClient, auth_headers: dict[str, str], tmp_path: Path
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=1.0)

    response = post_audio(client, auth_headers, audio, response_format="text")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "fake worker transcribed chunk-000 from 0.00s to 1.00s"


@pytest.mark.parametrize("audio_format", ["wav", "mp3", "m4a", "ogg", "webm", "flac"])
def test_supported_formats_are_normalized_for_the_worker(
    client: TestClient,
    auth_headers: dict[str, str],
    tmp_path: Path,
    audio_format: str,
) -> None:
    audio = generate_audio(
        tmp_path / f"clip.{audio_format}", seconds=0.5, audio_format=audio_format
    )

    response = post_audio(client, auth_headers, audio)

    assert response.status_code == 200, response.text
    text = response.json()["text"]
    assert text.startswith("fake worker transcribed chunk-000 from 0.00s to ")
    assert re.search(r"to 0\.5\d*s$", text)


def test_language_and_full_chunk_list_are_sent_in_one_worker_call(
    client: TestClient,
    auth_headers: dict[str, str],
    tmp_path: Path,
    worker_url: str,
    gateway_files: GatewayFiles,
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=1.0)

    response = post_audio(client, auth_headers, audio, language="fr")

    assert response.status_code == 200, response.text
    assert fake_worker_state(worker_url)["request_count"] == 1
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["request_id"] == response.headers["x-request-id"]
    assert last_request["model"]["id"] == "fake-echo"
    assert last_request["model"]["path"].endswith("fake-echo")
    assert len(last_request["chunks"]) == 1
    chunk = last_request["chunks"][0]
    assert chunk["id"] == "chunk-000"
    assert chunk["path"].startswith(str(gateway_files.state))
    assert chunk["path"].endswith("normalized.wav")
    assert chunk["start"] == 0.0
    assert chunk["end"] == pytest.approx(1.0, abs=0.01)
    assert last_request["options"]["language"] == "fr"
    assert last_request["options"]["adapter_options"] == {}


def test_staging_audio_is_deleted_after_success(
    client: TestClient,
    auth_headers: dict[str, str],
    tmp_path: Path,
    gateway_files: GatewayFiles,
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    response = post_audio(client, auth_headers, audio)

    assert response.status_code == 200, response.text
    assert_no_files(gateway_files.state)


def test_staging_audio_is_deleted_after_worker_failure(
    client: TestClient,
    auth_headers: dict[str, str],
    tmp_path: Path,
    gateway_files: GatewayFiles,
    worker_url: str,
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    control_fake_worker(worker_url, fail_next=1)

    response = post_audio(client, auth_headers, audio)

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.json()["error"]["code"] == "worker_unavailable"
    assert_no_files(gateway_files.state)


def test_audio_over_the_sync_cap_is_rejected_with_jobs_guidance(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(
        tmp_path, worker_url=worker_url, sync_max_duration_seconds=1.0
    )
    app = create_app(files.config, files.secrets)
    audio = generate_audio(tmp_path / "long.wav", seconds=2.0)

    with TestClient(app) as client:
        response = post_audio(client, auth_headers, audio)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "sync_duration_exceeded"
    assert error["param"] == "file"
    assert "/v1/jobs" in error["message"]
    assert_no_files(files.state)


def test_normalized_duration_is_rechecked_against_the_sync_cap(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = write_gateway_files(
        tmp_path, worker_url=worker_url, sync_max_duration_seconds=1.0
    )
    app = create_app(files.config, files.secrets)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    probes = iter([0.5, 2.0])

    def fake_probe(_path: Path) -> float:
        return next(probes)

    monkeypatch.setattr("asr_gateway.ingest.probe_duration", fake_probe)

    with TestClient(app) as client:
        response = post_audio(client, auth_headers, audio)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "sync_duration_exceeded"
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert_no_files(files.state)


def test_upload_over_the_size_cap_is_rejected(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url, max_upload_bytes=1024)
    app = create_app(files.config, files.secrets)
    audio = tmp_path / "large.bin"
    audio.write_bytes(b"x" * 2048)

    with TestClient(app) as client:
        response = post_audio(client, auth_headers, audio)

    assert response.status_code == 413
    error = response.json()["error"]
    assert error["code"] == "file_too_large"
    assert error["param"] == "file"
    assert_no_files(files.state)


def test_unsupported_audio_is_rejected(
    client: TestClient,
    auth_headers: dict[str, str],
    tmp_path: Path,
    gateway_files: GatewayFiles,
) -> None:
    audio = tmp_path / "notes.txt"
    audio.write_text("this is not audio", encoding="utf-8")

    response = post_audio(client, auth_headers, audio, content_type="text/plain")

    assert response.status_code == 415
    assert response.json()["error"]["code"] == "unsupported_audio_format"
    assert_no_files(gateway_files.state)


def test_empty_upload_is_rejected(
    client: TestClient, auth_headers: dict[str, str], tmp_path: Path
) -> None:
    audio = tmp_path / "empty.wav"
    audio.write_bytes(b"")

    response = post_audio(client, auth_headers, audio, content_type="audio/wav")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_file"


def test_missing_file_returns_422_envelope(
    client: TestClient, auth_headers: dict[str, str]
) -> None:
    response = client.post(
        "/v1/audio/transcriptions",
        headers=auth_headers,
        data={"model": "fake-echo"},
    )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert set(error) == {"message", "type", "param", "code"}


def test_unsupported_response_format_returns_422_without_calling_the_worker(
    client: TestClient,
    auth_headers: dict[str, str],
    tmp_path: Path,
    worker_url: str,
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    response = post_audio(client, auth_headers, audio, response_format="verbose_json")

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "unsupported_response_format"
    assert fake_worker_state(worker_url)["request_count"] == 0
