from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asr_gateway import create_app
from asr_gateway.logging_setup import configure_logging
from tests.support import API_KEY, write_gateway_files, write_secrets_file


def test_gateway_emits_json_logs_with_request_ids_and_no_secrets(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, worker_url: str
) -> None:
    configure_logging()
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = create_app(files.config, files.secrets)

    with TestClient(app) as client:
        client.get(
            "/v1/models",
            headers={
                "Authorization": f"Bearer {API_KEY}",
                "X-Request-ID": "log-test-request",
            },
        )
        client.get(
            "/v1/models",
            headers={
                "Authorization": "Bearer sk-should-never-be-logged",
                "X-Request-ID": "log-test-failure",
            },
        )

    output = capsys.readouterr().out
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    completed = [record for record in records if record.get("event") == "request.completed"]

    assert [record["request_id"] for record in completed] == [
        "log-test-request",
        "log-test-failure",
    ]
    assert completed[0]["status_code"] == 200
    assert completed[0]["api_key_label"] == "tests"
    assert completed[1]["status_code"] == 401
    assert "api_key_label" not in completed[1]
    assert API_KEY not in output
    assert "sk-should-never-be-logged" not in output


def test_restricted_key_errors_do_not_leak_the_key_into_logs(
    capsys: pytest.CaptureFixture[str], tmp_path: Path, worker_url: str
) -> None:
    configure_logging()
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    write_secrets_file(
        files.secrets,
        keys=[
            {
                "label": "logged-key",
                "key": "sk-never-log-this-value",
                "allowed_models": ["fake-echo"],
            }
        ],
    )
    app = create_app(files.config, files.secrets)

    with TestClient(app) as client:
        response = client.get(
            "/v1/models",
            headers={"Authorization": "Bearer sk-never-log-this-value"},
        )

    assert response.status_code == 200
    output = capsys.readouterr().out
    assert "sk-never-log-this-value" not in output
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    completed = [record for record in records if record.get("event") == "request.completed"]
    assert completed[0]["api_key_label"] == "logged-key"
