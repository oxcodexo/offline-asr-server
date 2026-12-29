"""Supervisor catalog sync, gateway reconciliation, and recovery tests."""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import httpx
import uvicorn
from fastapi import FastAPI
from fastapi.testclient import TestClient

from asr_gateway.app import create_app_from_settings
from asr_gateway.catalog import manifest_to_payload
from asr_gateway.config import Settings, load_settings
from asr_gateway.manifest import Manifest, load_manifest
from asr_gateway.ops import create_ops_app
from asr_supervisor.app import create_supervisor_app
from asr_supervisor.health import HttpWorkerHealthProbe
from asr_supervisor.manager import WorkerManager
from tests.supervisor_support import (
    FakeDockerClient,
    StaticAddressResolver,
    async_wait_until,
    fake_model_spec,
    serve_app,
    wait_until,
    write_model_manifest,
    write_supervisor_files,
)
from tests.support import (
    ADMIN_KEY,
    API_KEY,
    INTERNAL_TOKEN,
    GatewayFiles,
    WholeAudioSpeechDetector,
    free_port,
    write_gateway_files,
)

ADMIN = {"Authorization": f"Bearer {ADMIN_KEY}"}
INTERNAL = {"Authorization": f"Bearer {INTERNAL_TOKEN}"}


def _payload(
    root: Path, name: str, entry: dict[str, Any]
) -> dict[str, Any]:
    manifest_path = root / f"{name}.toml"
    write_model_manifest(manifest_path, [entry])
    return manifest_to_payload(load_manifest(manifest_path))


def _supervisor_app(
    root: Path,
    worker_url: str,
    *,
    enabled: bool = False,
    images: dict[str, str] | None = None,
) -> tuple[FastAPI, FakeDockerClient]:
    base = fake_model_spec(root, "fake-echo", enabled=True)
    initial = dict(base)
    initial["enabled"] = enabled
    files = write_supervisor_files(
        root,
        models=[initial],
        images=images,
        health_check_interval_seconds=60.0,
        idle_check_interval_seconds=60.0,
    )
    docker = FakeDockerClient()
    app = create_supervisor_app(
        files.load(),
        docker=docker,
        health=HttpWorkerHealthProbe(),
        address_resolver=StaticAddressResolver(worker_url),
    )
    return app, docker


def test_supervisor_catalog_endpoint_validates_and_reconciles_workers(
    tmp_path: Path, worker_url: str
) -> None:
    root = tmp_path / "supervisor"
    app, docker = _supervisor_app(root, worker_url)
    base = fake_model_spec(root, "fake-echo", enabled=True)

    with TestClient(app) as client:
        unauthorized = client.post(
            "/v1/catalog",
            json={"generation": 0, "manifest": _payload(root, "base", base)},
        )
        assert unauthorized.status_code == 401
        assert unauthorized.json()["error"]["code"] == "unauthorized"

        invalid_shape = client.post(
            "/v1/catalog",
            headers=INTERNAL,
            json={"generation": -1, "manifest": {}},
        )
        assert invalid_shape.status_code == 422
        assert invalid_shape.json()["error"]["code"] == "invalid_request"

        bad_payload = _payload(root, "bad", base)
        bad_payload["models"][0]["path"] = str(root / "does-not-exist")
        invalid_manifest = client.post(
            "/v1/catalog",
            headers=INTERNAL,
            json={
                "generation": 1,
                "manifest": bad_payload,
            },
        )
        assert invalid_manifest.status_code == 422
        assert invalid_manifest.json()["error"]["code"] == "invalid_catalog"
        assert docker.specs == []

        preload_spec = dict(base)
        preload_spec["preload"] = True
        synced = client.post(
            "/v1/catalog",
            headers=INTERNAL,
            json={
                "generation": 2,
                "manifest": _payload(root, "enable", preload_spec),
                "reason": "enable",
            },
        )
        assert synced.status_code == 200, synced.text
        assert synced.json() == {
            "generation": 2,
            "accepted": True,
            "enabled_models": ["fake-echo"],
        }
        wait_until(
            lambda: client.get("/v1/workers", headers=INTERNAL).json()["workers"][0][
                "state"
            ]
            == "running",
            message="preloaded catalog model did not start",
        )
        assert len(docker.containers_for_model("fake-echo")) == 1

        changed = dict(base)
        changed["idle_ttl_seconds"] = 1200
        changed["preload"] = False
        removed = client.post(
            "/v1/catalog",
            headers=INTERNAL,
            json={
                "generation": 3,
                "manifest": _payload(root, "changed", changed),
                "reason": "import",
            },
        )
        assert removed.status_code == 200, removed.text
        assert removed.json()["enabled_models"] == ["fake-echo"]
        wait_until(
            lambda: docker.containers_for_model("fake-echo") == [],
            message="changed catalog model was not stopped",
        )
        workers = client.get("/v1/workers", headers=INTERNAL).json()["workers"]
        assert len(workers) == 1
        assert workers[0]["state"] == "stopped"
        assert len(docker.specs_for_model("fake-echo")) == 1

        disabled = dict(changed)
        disabled["enabled"] = False
        cleared = client.post(
            "/v1/catalog",
            headers=INTERNAL,
            json={
                "generation": 4,
                "manifest": _payload(root, "disabled", disabled),
                "reason": "disable",
            },
        )
        assert cleared.status_code == 200
        assert cleared.json()["enabled_models"] == []
        assert client.get("/v1/workers", headers=INTERNAL).json()["workers"] == []


def test_supervisor_catalog_rejects_adapter_without_image_allowlist(
    tmp_path: Path, worker_url: str
) -> None:
    root = tmp_path / "supervisor"
    app, _docker = _supervisor_app(
        root, worker_url, images={"fihria": "asr/worker-qwen-hf:0.1.0"}
    )
    base = fake_model_spec(root, "fake-echo", enabled=True)
    with TestClient(app) as client:
        rejected = client.post(
            "/v1/catalog",
            headers=INTERNAL,
            json={"generation": 1, "manifest": _payload(root, "base", base)},
        )
        assert rejected.status_code == 422
        assert rejected.json()["error"]["code"] == "invalid_catalog"
        assert "image" in rejected.json()["error"]["message"]


def test_apply_catalog_waits_for_active_leases_before_stopping(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        root = tmp_path / "drain"
        spec = fake_model_spec(root, "fake-echo", enabled=True)
        files = write_supervisor_files(
            root,
            models=[spec],
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        manager = WorkerManager(
            files.load(),
            docker=docker,
            health=HttpWorkerHealthProbe(),
            address_resolver=StaticAddressResolver(worker_url),
        )
        await manager.start()
        try:
            ensured = await manager.ensure_worker("fake-echo", request_id="req-lease")
            assert ensured.state == "running"
            empty_manifest = Manifest(allow_gpu_oversubscription=False, models=[])
            apply_task = asyncio.create_task(manager.apply_catalog(empty_manifest))
            await async_wait_until(
                lambda: manager.status("fake-echo").state == "stopping",
                message="catalog sync did not begin draining worker",
            )
            assert docker.containers_for_model("fake-echo")
            assert not apply_task.done()
            await manager.release_worker("fake-echo", ensured.lease_id)
            await asyncio.wait_for(apply_task, timeout=3.0)
            assert docker.containers_for_model("fake-echo") == []
        finally:
            await manager.stop()

    asyncio.run(scenario())


@dataclass
class GatewayStack:
    gateway_url: str
    ops_url: str
    gateway_app: FastAPI
    supervisor_app: FastAPI | None
    supervisor_url: str
    docker: FakeDockerClient | None
    files: GatewayFiles
    settings: Settings


def _two_model_gateway_files(
    root: Path, worker_url: str, supervisor_url: str
) -> GatewayFiles:
    files = write_gateway_files(
        root,
        worker_url=worker_url,
        admin_key=ADMIN_KEY,
        api_keys=[
            {"label": "tests", "key": API_KEY, "rate_limit_per_minute": 100_000}
        ],
    )
    second_path = files.model_path.parent / "second-model"
    second_path.mkdir(parents=True, exist_ok=True)
    files.manifest.write_text(
        "[[models]]\n"
        'id = "fake-echo"\n'
        "enabled = true\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(files.model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n'
        "capabilities = { segments = true }\n"
        "\n[[models]]\n"
        'id = "second-model"\n'
        "enabled = false\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(second_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.4\n"
        "tensor_parallel_size = 1\n"
        'languages = ["en"]\n'
        "capabilities = { segments = true }\n",
        encoding="utf-8",
    )
    with files.config.open("a", encoding="utf-8") as handle:
        handle.write(
            "\n[supervisor]\n"
            f"base_url = {json.dumps(supervisor_url)}\n"
            "request_timeout_seconds = 3\n"
            "health_timeout_seconds = 0.5\n"
        )
    return files


@contextmanager
def _serve_on_port(app: FastAPI, port: int) -> Iterator[str]:
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True, name="test-fixed")
    thread.start()
    deadline = time.monotonic() + 10
    while not server.started and time.monotonic() < deadline:
        if not thread.is_alive():
            raise RuntimeError("test app failed to start")
        time.sleep(0.01)
    if not server.started:
        raise RuntimeError("test app did not start in time")
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        server.should_exit = True
        thread.join(timeout=10)


@contextmanager
def _gateway_stack(
    tmp_path: Path,
    worker_url: str,
    supervisor_url: str,
) -> Iterator[GatewayStack]:
    files = _two_model_gateway_files(
        tmp_path / "gateway", worker_url, supervisor_url
    )
    settings = load_settings(files.config, files.secrets)
    gateway_app = create_app_from_settings(
        settings, vad_detector=WholeAudioSpeechDetector()
    )
    ops_app = create_ops_app(settings, gateway_app.state.worker_router)
    with serve_app(gateway_app) as gateway_url, serve_app(ops_app) as ops_url:
        yield GatewayStack(
            gateway_url=gateway_url,
            ops_url=ops_url,
            gateway_app=gateway_app,
            supervisor_app=None,
            supervisor_url=supervisor_url,
            docker=None,
            files=files,
            settings=settings,
        )


def _catalog(client_url: str) -> dict[str, Any]:
    response = httpx.get(
        f"{client_url}/v1/admin/models/catalog",
        headers=ADMIN,
        timeout=5.0,
        trust_env=False,
    )
    assert response.status_code == 200, response.text
    return cast(dict[str, Any], response.json())


def _supervisor_workers(supervisor_url: str) -> list[dict[str, Any]]:
    response = httpx.get(
        f"{supervisor_url}/v1/workers",
        headers=INTERNAL,
        timeout=5.0,
        trust_env=False,
    )
    assert response.status_code == 200, response.text
    return cast(list[dict[str, Any]], response.json()["workers"])


def test_gateway_catalog_mutations_sync_to_supervisor_and_readyz(
    tmp_path: Path, worker_url: str
) -> None:
    supervisor_root = tmp_path / "supervisor"
    supervisor_app, docker = _supervisor_app(supervisor_root, worker_url)
    with serve_app(supervisor_app) as supervisor_url, _gateway_stack(
        tmp_path, worker_url, supervisor_url
    ) as stack:
        wait_until(
            lambda: _catalog(stack.gateway_url)["catalog"]["sync"][
                "synchronized"
            ]
            is True,
            message="gateway catalog did not synchronize",
        )
        wait_until(
            lambda: [w["model_id"] for w in _supervisor_workers(supervisor_url)]
            == ["fake-echo"],
            message="supervisor did not receive startup catalog",
        )
        assert _catalog(stack.gateway_url)["catalog"]["generation"] == 0

        ready = httpx.get(f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False)
        assert ready.status_code == 200, ready.text
        assert ready.json()["checks"]["control_database"] == "ok"
        assert ready.json()["checks"]["catalog_sync"] == "ok"

        disabled = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/disable",
            headers=ADMIN,
            timeout=10.0,
            trust_env=False,
        )
        assert disabled.status_code == 200, disabled.text
        assert disabled.json()["enabled"] is False
        catalog = _catalog(stack.gateway_url)
        assert catalog["catalog"]["generation"] == 1
        assert catalog["catalog"]["sync"]["generation"] == 1
        wait_until(
            lambda: _supervisor_workers(supervisor_url) == [],
            message="supervisor did not remove disabled model",
        )

        enabled = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/enable",
            headers=ADMIN,
            timeout=10.0,
            trust_env=False,
        )
        assert enabled.status_code == 200, enabled.text
        assert enabled.json()["enabled"] is True
        assert _catalog(stack.gateway_url)["catalog"]["generation"] == 2
        wait_until(
            lambda: [w["model_id"] for w in _supervisor_workers(supervisor_url)]
            == ["fake-echo"],
            message="supervisor did not add re-enabled model",
        )
        assert docker is not None
        # The gateway model has preload=false, so the supervisor record stays
        # stopped until a request acquires it.
        workers = _supervisor_workers(supervisor_url)
        assert workers[0]["state"] == "stopped"

        import_toml = stack.files.manifest.read_text(encoding="utf-8")
        changed = import_toml.replace(
            'gpu_memory_utilization = 0.4', "gpu_memory_utilization = 0.3", 1
        )
        applied = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/import/apply",
            headers=ADMIN,
            json={"toml": changed},
            timeout=10.0,
            trust_env=False,
        )
        assert applied.status_code == 200, applied.text
        assert applied.json()["generation"] == 3
        assert _catalog(stack.gateway_url)["catalog"]["sync"][
            "synchronized"
        ] is True


def test_gateway_supervisor_unavailable_returns_503_without_state_change_and_recovers(
    tmp_path: Path, worker_url: str
) -> None:
    port = free_port()
    supervisor_url = f"http://127.0.0.1:{port}"
    with _gateway_stack(tmp_path, worker_url, supervisor_url) as stack:
        wait_until(
            lambda: _catalog(stack.gateway_url)["catalog"]["sync"][
                "synchronized"
            ]
            is False,
            message="gateway unexpectedly synchronized without supervisor",
        )
        catalog = _catalog(stack.gateway_url)
        assert catalog["catalog"]["generation"] == 0
        assert catalog["catalog"]["sync"]["last_error"]

        degraded = httpx.get(
            f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False
        )
        assert degraded.status_code == 503
        checks = degraded.json()["checks"]
        assert checks["control_database"] == "ok"
        assert checks["catalog_sync"].startswith("unsynchronized")
        assert checks["control_plane"] != "ok"

        disable = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/disable",
            headers=ADMIN,
            timeout=10.0,
            trust_env=False,
        )
        assert disable.status_code == 503, disable.text
        assert disable.json()["error"]["code"] == "worker_unavailable"
        enable = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/second-model/enable",
            headers=ADMIN,
            timeout=10.0,
            trust_env=False,
        )
        assert enable.status_code == 503, enable.text
        assert enable.json()["error"]["code"] == "worker_unavailable"
        import_response = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/import/apply",
            headers=ADMIN,
            json={"toml": stack.files.manifest.read_text(encoding="utf-8")},
            timeout=10.0,
            trust_env=False,
        )
        assert import_response.status_code == 503, import_response.text

        after = _catalog(stack.gateway_url)
        assert after["catalog"]["generation"] == 0
        models = {model["id"]: model for model in after["data"]}
        assert models["fake-echo"]["enabled"] is True
        assert models["second-model"]["enabled"] is False
        audit = httpx.get(
            f"{stack.gateway_url}/v1/admin/audit?outcome=failure",
            headers=ADMIN,
            timeout=5.0,
            trust_env=False,
        ).json()
        actions = {entry["action"] for entry in audit["data"]}
        assert {"models.disable", "models.enable", "models.import"} <= actions

        supervisor_app, docker = _supervisor_app(
            tmp_path / "supervisor", worker_url
        )
        with _serve_on_port(supervisor_app, port):
            wait_until(
                lambda: _catalog(stack.gateway_url)["catalog"]["sync"][
                    "synchronized"
                ]
                is True,
                timeout=5.0,
                message="gateway did not resync after supervisor recovery",
            )
            wait_until(
                lambda: [w["model_id"] for w in _supervisor_workers(supervisor_url)]
                == ["fake-echo"],
                timeout=5.0,
                message="supervisor did not receive recovered catalog",
            )
            recovered = httpx.get(
                f"{stack.ops_url}/readyz", timeout=5.0, trust_env=False
            )
            assert recovered.status_code == 200, recovered.text
            assert recovered.json()["checks"]["catalog_sync"] == "ok"

            disabled = httpx.post(
                f"{stack.gateway_url}/v1/admin/models/fake-echo/disable",
                headers=ADMIN,
                timeout=10.0,
                trust_env=False,
            )
            assert disabled.status_code == 200, disabled.text
            enabled = httpx.post(
                f"{stack.gateway_url}/v1/admin/models/second-model/enable",
                headers=ADMIN,
                timeout=10.0,
                trust_env=False,
            )
            assert enabled.status_code == 200, enabled.text
            assert _catalog(stack.gateway_url)["catalog"]["generation"] == 2
            wait_until(
                lambda: [w["model_id"] for w in _supervisor_workers(supervisor_url)]
                == ["second-model"],
                timeout=5.0,
                message="supervisor did not reconcile after recovery",
            )
            assert docker.specs == []


def test_gateway_catalog_sync_rejection_leaves_state_unchanged(
    tmp_path: Path, worker_url: str
) -> None:
    root = tmp_path / "supervisor"
    app, _docker = _supervisor_app(
        root, worker_url, images={"fihria": "asr/worker-qwen-hf:0.1.0"}
    )
    with serve_app(app) as supervisor_url, _gateway_stack(
        tmp_path, worker_url, supervisor_url
    ) as stack:
        wait_until(
            lambda: _catalog(stack.gateway_url)["catalog"]["sync"]["last_error"]
            is not None,
            message="rejected sync did not record an error",
        )
        catalog = _catalog(stack.gateway_url)
        assert catalog["catalog"]["sync"]["synchronized"] is False
        assert "image" in catalog["catalog"]["sync"]["last_error"].lower()

        # Enabling another model that the supervisor will reject must not
        # change the gateway catalog.
        enable = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/second-model/enable",
            headers=ADMIN,
            timeout=10.0,
            trust_env=False,
        )
        assert enable.status_code == 422, enable.text
        assert enable.json()["error"]["code"] == "catalog_rejected"
        after = _catalog(stack.gateway_url)
        assert after["catalog"]["generation"] == 0
        models = {model["id"]: model for model in after["data"]}
        assert models["fake-echo"]["enabled"] is True
        assert models["second-model"]["enabled"] is False

        # Disabling the only enabled model yields an accepted empty catalog.
        disabled = httpx.post(
            f"{stack.gateway_url}/v1/admin/models/fake-echo/disable",
            headers=ADMIN,
            timeout=10.0,
            trust_env=False,
        )
        assert disabled.status_code == 200, disabled.text
        synced = _catalog(stack.gateway_url)
        assert synced["catalog"]["generation"] == 1
        assert synced["catalog"]["sync"]["synchronized"] is True
