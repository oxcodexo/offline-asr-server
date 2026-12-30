from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from asr_gateway import create_app
from tests.support import (
    API_KEY,
    WholeAudioSpeechDetector,
    fake_worker_last_request,
    fake_worker_state,
    generate_audio,
    write_gateway_files,
    write_secrets_file,
)


def test_models_requires_bearer_authentication(client: TestClient) -> None:
    response = client.get("/v1/models")

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert response.headers["x-request-id"]
    body = response.json()
    assert body["error"]["code"] == "invalid_api_key"
    assert body["error"]["type"] == "invalid_request_error"
    assert set(body["error"]) == {"message", "type", "param", "code"}


def test_invalid_api_key_is_rejected(client: TestClient) -> None:
    response = client.get(
        "/v1/models", headers={"Authorization": "Bearer not-a-real-key"}
    )

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


def test_transcriptions_require_authentication_before_upload_validation(
    client: TestClient,
) -> None:
    response = client.post("/v1/audio/transcriptions", data={"model": "fake-echo"})

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "invalid_api_key"


def test_models_lists_only_enabled_manifest_models(
    tmp_path: Path, worker_url: str, auth_headers: dict[str, str]
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "tensor_parallel_size = 1\n"
        "\n[[models]]\n"
        'id = "disabled-template"\n'
        "enabled = false\n"
        'adapter = "fake"\n',
        encoding="utf-8",
    )
    app = create_app(files.config, files.secrets)

    with TestClient(app) as test_client:
        response = test_client.get("/v1/models", headers=auth_headers)

    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [model["id"] for model in body["data"]] == ["fake-echo"]
    assert body["data"][0]["object"] == "model"


def test_models_expose_aliases_languages_and_capabilities(
    tmp_path: Path, worker_url: str, auth_headers: dict[str, str]
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        'aliases = ["echo", "latest"]\n'
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "tensor_parallel_size = 1\n"
        'languages = ["Arabic", "en"]\n'
        "capabilities = { segments = true, word_timestamps = false, "
        "diarization = false, translation = false }\n"
        "\n[[models]]\n"
        'id = "disabled-template"\n'
        "enabled = false\n"
        'aliases = ["hidden"]\n'
        'adapter = "fake"\n'
        'languages = ["fr"]\n'
        "capabilities = { segments = true }\n",
        encoding="utf-8",
    )
    app = create_app(files.config, files.secrets)

    with TestClient(app) as test_client:
        response = test_client.get("/v1/models", headers=auth_headers)

    assert response.status_code == 200
    data = response.json()["data"]
    assert [model["id"] for model in data] == ["fake-echo"]
    model = data[0]
    assert model["aliases"] == ["echo", "latest"]
    assert model["languages"] == ["ar", "en"]
    assert model["capabilities"] == {
        "segments": True,
        "word_timestamps": False,
        "diarization": False,
        "translation": False,
        "speech_translation_targets": [],
        "language_detection": False,
        "prompt_support": False,
        "streaming": False,
        "alignment": False,
        "refinement": False,
        "vocal_isolation": False,
        "dictation_readiness": False,
    }


def test_alias_routes_to_the_canonical_model_id(
    tmp_path: Path, worker_url: str, auth_headers: dict[str, str]
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        'aliases = ["echo"]\n'
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n'
        "capabilities = { segments = true }\n",
        encoding="utf-8",
    )
    app = create_app(
        files.config,
        files.secrets,
        vad_detector=WholeAudioSpeechDetector(),
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/audio/transcriptions",
            headers=auth_headers,
            files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
            data={"model": "echo"},
        )

    assert response.status_code == 200, response.text
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["model"]["id"] == "fake-echo"


def test_request_id_is_generated_and_correlated(client: TestClient) -> None:
    generated = client.get("/v1/models", headers={"Authorization": f"Bearer {API_KEY}"})
    supplied = client.get(
        "/v1/models",
        headers={
            "Authorization": f"Bearer {API_KEY}",
            "X-Request-ID": "caller-request-123",
        },
    )

    assert generated.headers["x-request-id"]
    assert supplied.headers["x-request-id"] == "caller-request-123"


def test_missing_model_field_returns_422(
    client: TestClient, auth_headers: dict[str, str], tmp_path: Path
) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"not even audio")

    response = client.post(
        "/v1/audio/transcriptions",
        headers=auth_headers,
        files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
    )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_unknown_model_returns_model_not_found(
    client: TestClient, auth_headers: dict[str, str], tmp_path: Path
) -> None:
    audio = tmp_path / "clip.wav"
    audio.write_bytes(b"audio")

    response = client.post(
        "/v1/audio/transcriptions",
        headers=auth_headers,
        files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
        data={"model": "missing-model"},
    )

    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "model_not_found"
    assert error["param"] == "model"
    assert "missing-model" in error["message"]


def test_unknown_route_returns_error_envelope_with_request_id(
    client: TestClient, auth_headers: dict[str, str]
) -> None:
    response = client.get("/v1/unknown", headers=auth_headers)

    assert response.status_code == 404
    assert response.headers["x-request-id"]
    assert response.json()["error"]["type"] == "invalid_request_error"


def test_disabled_model_returns_model_not_found(
    tmp_path: Path, worker_url: str, auth_headers: dict[str, str]
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    files.manifest.write_text(
        '[[models]]\nid = "fake-echo"\nenabled = false\nadapter = "fake"\n',
        encoding="utf-8",
    )
    app = create_app(files.config, files.secrets)

    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/audio/transcriptions",
            headers=auth_headers,
            files={"file": ("clip.wav", b"audio", "audio/wav")},
            data={"model": "fake-echo"},
        )

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"


def write_two_model_manifest(
    files: Any, worker_url: str, *, allowed_alias: str = "echo"
) -> dict[str, str]:
    other_path = files.model_path.parent / "other-model"
    other_path.mkdir()
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        f'aliases = ["{allowed_alias}"]\n'
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n'
        "\n[[models]]\n"
        'id = "other-model"\n'
        "enabled = true\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(other_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n',
        encoding="utf-8",
    )
    return {
        "fake_echo": str(files.model_path),
        "other_model": str(other_path),
    }


def test_api_key_allowlist_rejects_disallowed_model_with_403(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    write_two_model_manifest(files, worker_url)
    write_secrets_file(
        files.secrets,
        keys=[
            {
                "label": "restricted",
                "key": "sk-restricted-key",
                "allowed_models": ["echo"],
            }
        ],
    )
    app = create_app(files.config, files.secrets)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    headers = {"Authorization": "Bearer sk-restricted-key"}

    with TestClient(app) as test_client:
        denied = test_client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
            data={"model": "other-model"},
        )
        allowed_by_id = test_client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
            data={"model": "fake-echo"},
        )
        allowed_by_alias = test_client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
            data={"model": "echo"},
        )

    assert denied.status_code == 403
    error = denied.json()["error"]
    assert error["code"] == "model_not_allowed"
    assert error["param"] == "model"
    assert "other-model" in error["message"]
    assert "sk-restricted-key" not in denied.text
    assert allowed_by_id.status_code == 200, allowed_by_id.text
    assert allowed_by_alias.status_code == 200, allowed_by_alias.text


def test_empty_model_allowlist_denies_every_model(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    write_secrets_file(
        files.secrets,
        keys=[
            {
                "label": "blocked",
                "key": "sk-blocked-key",
                "allowed_models": [],
            }
        ],
    )
    app = create_app(files.config, files.secrets)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)

    with TestClient(app) as test_client:
        response = test_client.post(
            "/v1/audio/transcriptions",
            headers={"Authorization": "Bearer sk-blocked-key"},
            files={"file": ("clip.wav", audio.read_bytes(), "audio/wav")},
            data={"model": "fake-echo"},
        )

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "model_not_allowed"
    assert fake_worker_state(worker_url)["request_count"] == 0


def test_rate_limit_returns_429_with_retry_after(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    write_secrets_file(
        files.secrets,
        keys=[
            {
                "label": "limited",
                "key": "sk-limited-key",
                "rate_limit_per_minute": 1,
            }
        ],
    )
    app = create_app(files.config, files.secrets)
    headers = {"Authorization": "Bearer sk-limited-key"}

    with TestClient(app) as test_client:
        first = test_client.get("/v1/models", headers=headers)
        second = test_client.get("/v1/models", headers=headers)

    assert first.status_code == 200
    assert second.status_code == 429
    error = second.json()["error"]
    assert error["code"] == "rate_limit_exceeded"
    assert error["type"] == "rate_limit_error"
    retry_after = int(second.headers["retry-after"])
    assert 1 <= retry_after <= 60
    assert "sk-limited-key" not in second.text


def test_rate_limit_is_enforced_per_api_key(tmp_path: Path, worker_url: str) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    write_secrets_file(
        files.secrets,
        keys=[
            {
                "label": "first-key",
                "key": "sk-first-key",
                "rate_limit_per_minute": 1,
            },
            {
                "label": "second-key",
                "key": "sk-second-key",
                "rate_limit_per_minute": 1,
            },
        ],
    )
    app = create_app(files.config, files.secrets)
    first_headers = {"Authorization": "Bearer sk-first-key"}
    second_headers = {"Authorization": "Bearer sk-second-key"}

    with TestClient(app) as test_client:
        first = test_client.get("/v1/models", headers=first_headers)
        first_again = test_client.get("/v1/models", headers=first_headers)
        second = test_client.get("/v1/models", headers=second_headers)

    assert first.status_code == 200
    assert first_again.status_code == 429
    assert second.status_code == 200


def test_default_rate_limit_allows_60_requests_per_minute(
    tmp_path: Path, worker_url: str, auth_headers: dict[str, str]
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = create_app(files.config, files.secrets)

    with TestClient(app) as test_client:
        statuses = [
            test_client.get("/v1/models", headers=auth_headers).status_code
            for _ in range(61)
        ]

    assert statuses[:60] == [200] * 60
    assert statuses[60] == 429
