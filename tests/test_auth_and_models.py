from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from asr_gateway import create_app
from tests.support import API_KEY, write_gateway_files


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


def test_request_id_is_generated_and_correlated(client: TestClient) -> None:
    generated = client.get(
        "/v1/models", headers={"Authorization": f"Bearer {API_KEY}"}
    )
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
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = false\n"
        'adapter = "fake"\n',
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
