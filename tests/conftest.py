from __future__ import annotations

import socket
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import uvicorn
from fastapi.testclient import TestClient

from asr_fake_worker import create_fake_worker_app
from asr_gateway import create_app
from tests.support import (
    API_KEY,
    INTERNAL_TOKEN,
    GatewayFiles,
    reset_fake_worker,
    write_gateway_files,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@pytest.fixture(scope="session")
def fake_worker_url() -> Iterator[str]:
    port = _free_port()
    app = create_fake_worker_app(INTERNAL_TOKEN)
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True, name="fake-worker")
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        if not thread.is_alive():
            raise RuntimeError("fake worker failed to start")
        time.sleep(0.01)
    if not server.started:
        raise RuntimeError("fake worker did not start in time")
    url = f"http://127.0.0.1:{port}"
    try:
        yield url
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@pytest.fixture()
def worker_url(fake_worker_url: str) -> str:
    reset_fake_worker(fake_worker_url)
    return fake_worker_url


@pytest.fixture()
def gateway_files(tmp_path: Path, worker_url: str) -> GatewayFiles:
    return write_gateway_files(tmp_path, worker_url=worker_url)


@pytest.fixture()
def client(gateway_files: GatewayFiles) -> Iterator[TestClient]:
    app = create_app(gateway_files.config, gateway_files.secrets)
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture()
def auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {API_KEY}"}
