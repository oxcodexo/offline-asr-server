"""Rich OpenAI-compatible batch transcription contract tests."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient

from asr_gateway import create_app
from asr_gateway.audio import NoAudioTrackError
from tests.support import (
    API_HEADERS,
    API_KEY,
    GatewayFiles,
    WholeAudioSpeechDetector,
    control_fake_worker,
    fake_worker_last_request,
    fake_worker_state,
    generate_audio,
    write_gateway_files,
)


def _assert_clean(files: GatewayFiles) -> None:
    for subdirectory in ("jobs", "requests"):
        root = files.state / subdirectory
        entries = list(root.rglob("*")) if root.is_dir() else []
        assert entries == [], f"{subdirectory} not clean: {entries}"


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
        response = client.get(f"/v1/jobs/{job_id}", headers=headers)
        assert response.status_code == 200, response.text
        last = response.json()
        if last["status"] == status:
            return last
        if last["status"] in {"succeeded", "failed", "cancelled"}:
            raise AssertionError(
                f"job reached {last['status']!r} while waiting for {status!r}: {last}"
            )
        time.sleep(0.01)
    raise AssertionError(f"job did not reach {status!r}; last state: {last}")


def _write_model_manifest(
    files: GatewayFiles,
    *,
    worker_url: str,
    aliases: list[str] | None = None,
    languages: list[str] | None = None,
    capabilities: dict[str, Any] | None = None,
    enabled: bool = True,
) -> None:
    alias_list = aliases or []
    language_list = ["en"] if languages is None else languages
    capability_map: dict[str, Any] = (
        {"segments": True} if capabilities is None else capabilities
    )
    capability_lines = ", ".join(
        f"{name} = "
        + (str(value).lower() if isinstance(value, bool) else json.dumps(value))
        for name, value in capability_map.items()
    )
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        f"enabled = {str(enabled).lower()}\n"
        f"aliases = {json.dumps(alias_list)}\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "tensor_parallel_size = 1\n"
        f"languages = {json.dumps(language_list)}\n"
        f"capabilities = {{ {capability_lines} }}\n",
        encoding="utf-8",
    )


def _client(
    tmp_path: Path,
    worker_url: str,
    *,
    aliases: list[str] | None = None,
    languages: list[str] | None = None,
    capabilities: dict[str, Any] | None = None,
    enabled: bool = True,
) -> tuple[TestClient, GatewayFiles]:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        api_keys=[
            {
                "label": "tests",
                "key": API_KEY,
                "rate_limit_per_minute": 100_000,
            }
        ],
    )
    _write_model_manifest(
        files,
        worker_url=worker_url,
        aliases=aliases,
        languages=languages,
        capabilities=capabilities,
        enabled=enabled,
    )
    return (
        TestClient(
            create_app(
                files.config,
                files.secrets,
                vad_detector=WholeAudioSpeechDetector(),
            )
        ),
        files,
    )


def _post_sync(
    client: TestClient,
    audio: Path,
    **data: Any,
) -> httpx.Response:
    payload: dict[str, Any] = {"model": "fake-echo"}
    payload.update(data)
    return cast(
        httpx.Response,
        client.post(
            "/v1/audio/transcriptions",
            headers=API_HEADERS,
            files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
            data=payload,
        ),
    )


def _post_job(
    client: TestClient,
    audio: Path,
    **data: Any,
) -> httpx.Response:
    payload: dict[str, Any] = {"model": "fake-echo"}
    payload.update(data)
    return cast(
        httpx.Response,
        client.post(
            "/v1/jobs",
            headers=API_HEADERS,
            files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
            data=payload,
        ),
    )


def test_sync_temperature_forwards_and_sets_segment_metadata(
    tmp_path: Path, worker_url: str
) -> None:
    client, files = _client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = _post_sync(
            client,
            audio,
            response_format="verbose_json",
            temperature="0.25",
        )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["task"] == "transcribe"
    assert body["text"]
    assert body["segments"][0]["temperature"] == pytest.approx(0.25)
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["options"]["temperature"] == 0.25
    _assert_clean(files)


@pytest.mark.parametrize("temperature", ["0", "1", "0.75"])
def test_sync_temperature_accepts_bounded_boundaries(
    tmp_path: Path, worker_url: str, temperature: str
) -> None:
    client, files = _client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = _post_sync(client, audio, temperature=temperature)

    assert response.status_code == 200, response.text
    assert fake_worker_state(worker_url)["request_count"] == 1
    _assert_clean(files)


@pytest.mark.parametrize(
    "temperature", ["-0.01", "1.01", "nan", "inf", "-inf", "true", "abc"]
)
def test_sync_rejects_invalid_temperature_without_worker_call(
    tmp_path: Path, worker_url: str, temperature: str
) -> None:
    client, files = _client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = _post_sync(client, audio, temperature=temperature)

    assert response.status_code == 422
    error = response.json()["error"]
    assert set(error) == {"message", "type", "param", "code"}
    assert error["code"] == "invalid_temperature"
    assert error["param"] == "temperature"
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert fake_worker_state(worker_url)["started_count"] == 0
    _assert_clean(files)


@pytest.mark.parametrize(
    "temperature", [-0.1, 1.1, True, "nan", "abc", ""]
)
def test_job_rejects_invalid_temperature_without_worker_call(
    tmp_path: Path, worker_url: str, temperature: object
) -> None:
    client, files = _client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    raw_temperature = (
        temperature if isinstance(temperature, str) else json.dumps(temperature)
    )
    with client:
        response = _post_job(client, audio, temperature=raw_temperature)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_temperature"
    assert error["param"] == "temperature"
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert fake_worker_state(worker_url)["started_count"] == 0
    _assert_clean(files)


def test_job_rejects_boolean_temperature_in_json(tmp_path: Path, worker_url: str) -> None:
    client, files = _client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    encoded = base64.b64encode(audio.read_bytes()).decode("ascii")

    with client:
        response = client.post(
            "/v1/jobs",
            headers=API_HEADERS,
            json={
                "model": "fake-echo",
                "audio_base64": encoded,
                "temperature": True,
            },
        )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_temperature"
    assert fake_worker_state(worker_url)["started_count"] == 0
    _assert_clean(files)


def test_job_rejects_invalid_response_format(tmp_path: Path, worker_url: str) -> None:
    client, files = _client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = _post_job(client, audio, response_format="xml")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "unsupported_response_format"
    assert error["param"] == "response_format"
    assert fake_worker_state(worker_url)["started_count"] == 0
    _assert_clean(files)


def test_prompt_and_temperature_forward_when_prompt_supported(
    tmp_path: Path, worker_url: str
) -> None:
    control_fake_worker(
        worker_url,
        capabilities={"segments": True, "prompt_support": True},
    )
    client, files = _client(
        tmp_path,
        worker_url,
        capabilities={"segments": True, "prompt_support": True},
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        sync_response = _post_sync(
            client, audio, prompt="Use product names", temperature="0.5"
        )
        assert sync_response.status_code == 200, sync_response.text
        last_request = fake_worker_last_request(worker_url)
        assert last_request is not None
        assert last_request["options"]["prompt"] == "Use product names"
        assert last_request["options"]["temperature"] == 0.5

        job_response = _post_job(
            client,
            audio,
            prompt="Domain vocabulary",
            temperature="0.2",
            response_format="verbose_json",
        )
        assert job_response.status_code == 202, job_response.text
        job_id = job_response.json()["id"]
        detail = wait_for_status(client, API_HEADERS, job_id, "succeeded")
    assert detail["result"]["text"]
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["options"]["prompt"] == "Domain vocabulary"
    assert last_request["options"]["temperature"] == 0.2
    _assert_clean(files)


def test_prompt_rejected_without_prompt_support_before_worker_start(
    tmp_path: Path, worker_url: str
) -> None:
    client, files = _client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        sync_response = _post_sync(client, audio, prompt="Domain terms")
        job_response = _post_job(client, audio, prompt="Domain terms")

    for response in (sync_response, job_response):
        assert response.status_code == 422
        error = response.json()["error"]
        assert error["code"] == "unsupported_capability"
        assert error["param"] == "prompt"
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert fake_worker_state(worker_url)["started_count"] == 0
    _assert_clean(files)


def test_http_stream_flag_points_to_websocket_without_worker_start(
    tmp_path: Path, worker_url: str
) -> None:
    control_fake_worker(
        worker_url,
        capabilities={"segments": True, "streaming": True},
    )
    client, files = _client(
        tmp_path,
        worker_url,
        capabilities={"segments": True, "streaming": True},
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        responses = (
            _post_sync(client, audio, stream="true"),
            _post_job(client, audio, stream="true"),
        )

    for response in responses:
        assert response.status_code == 422
        error = response.json()["error"]
        assert set(error) == {"message", "type", "param", "code"}
        assert error["code"] == "unsupported_streaming"
        assert error["param"] == "stream"
        assert "websocket" in error["message"].lower()
        assert "/v1/audio/stream" in error["message"]
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert fake_worker_state(worker_url)["started_count"] == 0
    _assert_clean(files)


def test_models_list_aliases_languages_tasks_capabilities_and_aliases_resolve(
    tmp_path: Path, worker_url: str
) -> None:
    control_fake_worker(
        worker_url,
        capabilities={
            "segments": True,
            "translation": True,
            "speech_translation_targets": ["fr"],
            "prompt_support": True,
            "word_timestamps": True,
        },
    )
    client, files = _client(
        tmp_path,
        worker_url,
        aliases=["echo", "latest"],
        languages=["English", "fr"],
        capabilities={
            "segments": True,
            "word_timestamps": True,
            "translation": True,
            "speech_translation_targets": ["fr"],
            "prompt_support": True,
        },
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        listing = client.get("/v1/models", headers=API_HEADERS)
        sync_response = _post_sync(client, audio, model="echo")
        job_response = _post_job(client, audio, model="latest")
        assert job_response.status_code == 202, job_response.text
        queued = job_response.json()
        detail = wait_for_status(client, API_HEADERS, queued["id"], "succeeded")

    assert listing.status_code == 200
    model = listing.json()["data"][0]
    assert model["id"] == "fake-echo"
    assert model["aliases"] == ["echo", "latest"]
    assert model["languages"] == ["en", "fr"]
    assert model["tasks"] == ["transcribe", "translate"]
    assert model["capabilities"]["prompt_support"] is True
    assert model["capabilities"]["word_timestamps"] is True
    assert sync_response.status_code == 200, sync_response.text
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["model"]["id"] == "fake-echo"
    assert queued["model"] == "fake-echo"
    assert detail["result"]["model"] == "fake-echo"
    _assert_clean(files)


def test_jobs_accept_rich_options_and_return_enriched_result_parity(
    tmp_path: Path, worker_url: str
) -> None:
    control_fake_worker(
        worker_url,
        capabilities={"segments": True, "prompt_support": True},
    )
    client, files = _client(
        tmp_path,
        worker_url,
        capabilities={"segments": True, "prompt_support": True},
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=1.0)

    with client:
        sync_verbose = _post_sync(
            client,
            audio,
            response_format="verbose_json",
            prompt="Hint",
            temperature="0.4",
            **{"timestamp_granularities[]": "segment"},
        )
        assert sync_verbose.status_code == 200, sync_verbose.text
        sync_body = sync_verbose.json()

        job_response = _post_job(
            client,
            audio,
            response_format="verbose_json",
            prompt="Hint",
            temperature="0.4",
            **{"timestamp_granularities[]": "segment"},
        )
        assert job_response.status_code == 202, job_response.text
        queued = job_response.json()
        assert queued["prompt"] == "Hint"
        assert queued["temperature"] == 0.4
        assert queued["response_format"] == "verbose_json"
        assert queued["task"] == "transcribe"
        detail = wait_for_status(client, API_HEADERS, queued["id"], "succeeded")

        srt_response = _post_job(client, audio, response_format="srt")
        assert srt_response.status_code == 202, srt_response.text
        srt_detail = wait_for_status(
            client, API_HEADERS, srt_response.json()["id"], "succeeded"
        )

    result = detail["result"]
    assert result["task"] == sync_body["task"] == "transcribe"
    assert result["language"] == sync_body["language"]
    assert result["duration"] == pytest.approx(sync_body["duration"], abs=0.05)
    assert result["duration_seconds"] == pytest.approx(sync_body["duration"], abs=0.05)
    assert result["text"] == sync_body["text"]
    assert result["response_format"] == "verbose_json"
    assert result["segments"] == sync_body["segments"]
    assert result["segments"][0]["temperature"] == 0.4
    assert set(result["segments"][0]) == set(sync_body["segments"][0])
    assert "srt" in srt_detail["result"]
    assert "--> 00:00:" in srt_detail["result"]["srt"]
    _assert_clean(files)


def test_missing_and_disabled_models_return_structured_error_envelopes(
    tmp_path: Path, worker_url: str
) -> None:
    client, files = _client(tmp_path / "enabled", worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        responses = (
            _post_sync(client, audio, model="missing-model"),
            _post_job(client, audio, model="missing-model"),
        )
    for response in responses:
        assert response.status_code == 404
        error = response.json()["error"]
        assert set(error) == {"message", "type", "param", "code"}
        assert error["code"] == "model_not_found"
        assert error["param"] == "model"

    disabled_client, disabled_files = _client(
        tmp_path / "disabled", worker_url, enabled=False
    )
    with disabled_client:
        disabled_responses = (
            _post_sync(disabled_client, audio),
            _post_job(disabled_client, audio),
        )
    for response in disabled_responses:
        assert response.status_code == 404
        error = response.json()["error"]
        assert set(error) == {"message", "type", "param", "code"}
        assert error["code"] == "model_not_found"
        assert error["param"] == "model"
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert fake_worker_state(worker_url)["started_count"] == 0
    _assert_clean(files)
    _assert_clean(disabled_files)


def test_no_audio_track_returns_typed_error_for_sync_and_jobs(
    tmp_path: Path,
    worker_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, files = _client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    def raise_no_track(*_args: Any, **_kwargs: Any) -> float:
        raise NoAudioTrackError("the file has no audio stream")

    monkeypatch.setattr("asr_gateway.ingest.probe_duration", raise_no_track)

    with client:
        responses = (
            _post_sync(client, audio),
            _post_job(client, audio),
        )

    for response in responses:
        assert response.status_code == 422
        error = response.json()["error"]
        assert set(error) == {"message", "type", "param", "code"}
        assert error["code"] == "no_audio_track"
        assert error["param"] == "file"
        assert "no audio stream" in error["message"].lower()
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert fake_worker_state(worker_url)["started_count"] == 0
    _assert_clean(files)
