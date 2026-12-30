from __future__ import annotations

import json
from pathlib import Path
from typing import Any, cast

import httpx
import pytest
from fastapi.testclient import TestClient

from asr_gateway import create_app
from tests.support import (
    GatewayFiles,
    WholeAudioSpeechDetector,
    assert_no_files,
    fake_worker_last_request,
    fake_worker_state,
    generate_audio,
    write_gateway_files,
)


def write_model_manifest(
    files: GatewayFiles,
    *,
    worker_url: str,
    languages: list[str] | None = None,
    capabilities: dict[str, Any] | None = None,
) -> None:
    language_list = ["en"] if languages is None else languages
    capability_map = {"segments": True} if capabilities is None else capabilities
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "tensor_parallel_size = 1\n"
        f"languages = {json.dumps(language_list)}\n"
        "capabilities = { "
        + ", ".join(
            f"{name} = "
            + (str(value).lower() if isinstance(value, bool) else json.dumps(value))
            for name, value in capability_map.items()
        )
        + " }\n",
        encoding="utf-8",
    )


def make_client(
    tmp_path: Path,
    worker_url: str,
    *,
    languages: list[str] | None = None,
    capabilities: dict[str, Any] | None = None,
) -> tuple[TestClient, GatewayFiles]:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    write_model_manifest(
        files, worker_url=worker_url, languages=languages, capabilities=capabilities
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


def post_transcription(
    client: TestClient,
    headers: dict[str, str],
    audio: Path,
    **data: Any,
) -> httpx.Response:
    payload: dict[str, Any] = {"model": "fake-echo"}
    payload.update(data)
    return cast(
        httpx.Response,
        client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
            data=payload,
        ),
    )


def test_language_hint_is_normalized_before_the_worker_call(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    client, _files = make_client(tmp_path, worker_url, languages=["English"])
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(client, auth_headers, audio, language=" EN ")

    assert response.status_code == 200, response.text
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["options"]["language"] == "en"


def test_unsupported_language_is_rejected_before_the_worker_starts(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    client, files = make_client(tmp_path, worker_url, languages=["en"])
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(client, auth_headers, audio, language="de")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "unsupported_language"
    assert error["param"] == "language"
    assert "de" in error["message"]
    assert "en" in error["message"]
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert_no_files(files.state)


def test_empty_language_list_accepts_any_language_hint(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    client, _files = make_client(tmp_path, worker_url, languages=[])
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(client, auth_headers, audio, language="FR")

    assert response.status_code == 200, response.text
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["options"]["language"] == "fr"


def test_missing_language_hint_is_allowed(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    client, _files = make_client(tmp_path, worker_url, languages=["en"])
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(client, auth_headers, audio)

    assert response.status_code == 200, response.text
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["options"]["language"] is None


def test_invalid_language_hint_is_rejected(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    client, _files = make_client(tmp_path, worker_url, languages=[])
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(client, auth_headers, audio, language="english!!")

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_language"
    assert error["param"] == "language"
    assert fake_worker_state(worker_url)["request_count"] == 0


@pytest.mark.parametrize(
    "field_name", ["timestamp_granularities[]", "timestamp_granularities"]
)
@pytest.mark.parametrize("granularity", ["word", "char"])
def test_non_segment_timestamp_granularity_is_rejected(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
    field_name: str,
    granularity: str,
) -> None:
    client, _files = make_client(tmp_path, worker_url, languages=["en"])
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(
            client, auth_headers, audio, **{field_name: granularity}
        )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "unsupported_capability"
    assert "timestamp" in (error["param"] or "")
    assert granularity in error["message"]
    assert fake_worker_state(worker_url)["request_count"] == 0


def test_segment_timestamp_granularity_is_accepted_when_supported(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    client, _files = make_client(
        tmp_path,
        worker_url,
        capabilities={"segments": True},
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(
            client,
            auth_headers,
            audio,
            **{"timestamp_granularities[]": "segment"},
        )

    assert response.status_code == 200, response.text


def test_segment_timestamp_granularity_is_rejected_when_model_lacks_segments(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    client, _files = make_client(
        tmp_path,
        worker_url,
        capabilities={"segments": False},
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(
            client,
            auth_headers,
            audio,
            **{"timestamp_granularities[]": "segment"},
        )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "unsupported_capability"
    assert "segment" in error["message"].lower()
    assert fake_worker_state(worker_url)["request_count"] == 0


@pytest.mark.parametrize("field_name", ["diarization", "diarize"])
def test_diarization_request_is_rejected(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
    field_name: str,
) -> None:
    client, _files = make_client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(
            client, auth_headers, audio, **{field_name: "true"}
        )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "unsupported_capability"
    assert "diarization" in error["message"].lower()
    assert fake_worker_state(worker_url)["request_count"] == 0


@pytest.mark.parametrize(
    "fields",
    [{"task": "translate"}, {"translation": "true"}],
)
def test_translation_request_is_rejected(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
    fields: dict[str, str],
) -> None:
    client, _files = make_client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(client, auth_headers, audio, **fields)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "unsupported_capability"
    assert "translat" in error["message"].lower()
    assert fake_worker_state(worker_url)["request_count"] == 0


def test_adapter_options_json_object_is_passed_through_unchanged(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    client, _files = make_client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    adapter_options = {
        "max_new_tokens": 128,
        "temperature": 0.0,
        "nested": {"flags": ["a", "b"], "enabled": True},
    }

    with client:
        response = post_transcription(
            client,
            auth_headers,
            audio,
            adapter_options=json.dumps(adapter_options),
        )

    assert response.status_code == 200, response.text
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["options"]["adapter_options"] == adapter_options


@pytest.mark.parametrize(
    "raw_options",
    ["not json", "[1, 2]", '"text"', "null", "123", "true"],
)
def test_adapter_options_must_be_a_json_object(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
    raw_options: str,
) -> None:
    client, _files = make_client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(
            client, auth_headers, audio, adapter_options=raw_options
        )

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "invalid_adapter_options"
    assert error["param"] == "adapter_options"
    assert fake_worker_state(worker_url)["request_count"] == 0


def test_missing_adapter_options_defaults_to_an_empty_object(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    client, _files = make_client(tmp_path, worker_url)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with client:
        response = post_transcription(client, auth_headers, audio)

    assert response.status_code == 200, response.text
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["options"]["adapter_options"] == {}
