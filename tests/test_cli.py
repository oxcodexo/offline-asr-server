from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx

from tests.support import API_KEY, write_gateway_files


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_gateway_process_starts_from_files_and_logs_json(tmp_path: Path, worker_url: str) -> None:
    port = _free_port()
    files = write_gateway_files(tmp_path, worker_url=worker_url, port=port)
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
    try:
        deadline = time.monotonic() + 15
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                stdout, stderr = process.communicate()
                raise AssertionError(
                    f"gateway exited early with {process.returncode}:\n{stdout}\n{stderr}"
                )
            try:
                response = httpx.get(
                    f"{base_url}/v1/models",
                    headers={"Authorization": f"Bearer {API_KEY}"},
                    timeout=1.0,
                    trust_env=False,
                )
                break
            except httpx.HTTPError as exc:
                last_error = exc
                time.sleep(0.05)
        else:
            raise AssertionError(f"gateway did not start: {last_error}")
        assert response.status_code == 200
        assert response.headers["x-request-id"]
        assert [model["id"] for model in response.json()["data"]] == ["fake-echo"]
    finally:
        process.terminate()
        stdout, stderr = process.communicate(timeout=10)

    records = [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]
    assert any(record.get("event") == "request.completed" for record in records)
    assert any(record.get("status_code") == 200 for record in records)
    assert API_KEY not in stdout
    assert API_KEY not in stderr
