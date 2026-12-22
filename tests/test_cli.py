from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import httpx

from tests.support import API_KEY, free_port, write_gateway_files


def _wait_for_url(
    url: str,
    *,
    process: subprocess.Popen[str],
    headers: dict[str, str] | None = None,
) -> httpx.Response:
    deadline = time.monotonic() + 15
    last_error: Exception | None = None
    while time.monotonic() < deadline:
        if process.poll() is not None:
            stdout, stderr = process.communicate()
            raise AssertionError(
                f"gateway exited early with {process.returncode}:\n{stdout}\n{stderr}"
            )
        try:
            return httpx.get(url, headers=headers, timeout=1.0, trust_env=False)
        except httpx.HTTPError as exc:
            last_error = exc
            time.sleep(0.05)
    raise AssertionError(f"gateway endpoint {url} did not start: {last_error}")


def test_gateway_process_starts_from_files_and_logs_json(
    tmp_path: Path, worker_url: str
) -> None:
    port = free_port()
    ops_port = free_port()
    files = write_gateway_files(
        tmp_path, worker_url=worker_url, port=port, ops_port=ops_port
    )
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "asr_gateway",
            "--config",
            str(files.config),
            "--secrets",
            str(files.secrets),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base_url = f"http://127.0.0.1:{port}"
    ops_url = f"http://127.0.0.1:{ops_port}"
    try:
        response = _wait_for_url(
            f"{base_url}/v1/models",
            process=process,
            headers={"Authorization": f"Bearer {API_KEY}"},
        )
        assert response.status_code == 200
        assert response.headers["x-request-id"]
        assert [model["id"] for model in response.json()["data"]] == ["fake-echo"]

        health = _wait_for_url(f"{ops_url}/healthz", process=process)
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        ready = _wait_for_url(f"{ops_url}/readyz", process=process)
        assert ready.status_code == 200
        assert ready.json()["status"] == "ok"
    finally:
        process.terminate()
        stdout, stderr = process.communicate(timeout=10)

    records = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    assert any(record.get("event") == "request.completed" for record in records)
    assert any(record.get("status_code") == 200 for record in records)
    assert API_KEY not in stdout
    assert API_KEY not in stderr
