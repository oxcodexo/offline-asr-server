"""Test support for supervisor and Docker lifecycle tests.

The default tests never touch Docker or a GPU: they use an in-memory Docker
boundary plus the session's fake worker HTTP server.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI

from asr_supervisor.config import SupervisorConfig, load_supervisor_config
from asr_supervisor.docker import (
    LABEL_MANAGED,
    LABEL_MODEL_ID,
    LABEL_STACK,
    ContainerDeviceRequest,
    ContainerInfo,
    ContainerMount,
    ContainerSpec,
    DockerError,
)
from tests.support import API_KEY, INTERNAL_TOKEN, free_port, write_secrets_file


@dataclass(frozen=True)
class SupervisorFiles:
    config: Path
    secrets: Path
    state: Path
    manifest: Path
    model_paths: dict[str, Path]

    def load(self) -> SupervisorConfig:
        return load_supervisor_config(self.config, self.secrets)


def fake_model_spec(
    root: Path,
    model_id: str = "fake-echo",
    *,
    enabled: bool = True,
    preload: bool = False,
    idle_ttl_seconds: int = 900,
    adapter: str = "fake",
    gpu_ids: list[int] | None = None,
    gpu_memory_utilization: float = 0.9,
    tensor_parallel_size: int = 1,
    adapter_options: dict[str, Any] | None = None,
    aliases: list[str] | None = None,
) -> dict[str, Any]:
    model_path = root / "models" / model_id
    if enabled:
        model_path.mkdir(parents=True, exist_ok=True)
    entry: dict[str, Any] = {
        "id": model_id,
        "enabled": enabled,
        "adapter": adapter,
        "path": str(model_path),
        "gpu_ids": [0] if gpu_ids is None else gpu_ids,
        "gpu_memory_utilization": gpu_memory_utilization,
        "tensor_parallel_size": tensor_parallel_size,
        "preload": preload,
        "idle_ttl_seconds": idle_ttl_seconds,
        "chunk_max_seconds": 30.0,
        "languages": ["en"],
        "capabilities": {"segments": True},
        "adapter_options": adapter_options or {},
    }
    if aliases:
        entry["aliases"] = aliases
    return entry


def write_model_manifest(path: Path, models: list[dict[str, Any]]) -> None:
    lines: list[str] = []
    for model in models:
        lines.append("[[models]]")
        for key, value in model.items():
            lines.append(f"{key} = {_toml_value(value)}")
        lines.append("")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        items = ", ".join(
            f"{json.dumps(str(key))} = {_toml_value(item)}"
            for key, item in value.items()
        )
        return "{ " + items + " }"
    raise TypeError(f"unsupported TOML test value: {value!r}")


def write_supervisor_files(
    root: Path,
    *,
    manifest_path: Path | None = None,
    state_directory: Path | None = None,
    models: list[dict[str, Any]] | None = None,
    images: dict[str, str] | None = None,
    internal_token: str = INTERNAL_TOKEN,
    stack_id: str = "test-stack",
    network: str = "asr_internal",
    server_host: str = "127.0.0.1",
    server_port: int = 9100,
    worker_port: int = 9002,
    worker_host: str = "127.0.0.1",
    startup_timeout_seconds: float = 2.0,
    health_poll_interval_seconds: float = 0.01,
    health_check_interval_seconds: float = 0.05,
    health_failures_before_recreate: int = 2,
    idle_check_interval_seconds: float = 0.05,
    stop_timeout_seconds: float = 1.0,
    lease_ttl_seconds: float = 30.0,
    request_timeout_seconds: float = 0.5,
    extra_docker_lines: str = "",
) -> SupervisorFiles:
    root.mkdir(parents=True, exist_ok=True)
    if manifest_path is None:
        manifest_path = root / "models.toml"
        if models is None:
            models = [fake_model_spec(root)]
        write_model_manifest(manifest_path, models)
    else:
        manifest_path = manifest_path.resolve()

    if state_directory is None:
        state_directory = root / "state"
    state_directory.mkdir(parents=True, exist_ok=True)

    if images is None:
        images = {"fake": "asr/worker-fake:0.1.0"}

    config = root / "supervisor.toml"
    image_lines = "\n".join(
        f"{adapter} = {json.dumps(image)}" for adapter, image in images.items()
    )
    config.write_text(
        "[server]\n"
        f"host = {json.dumps(server_host)}\n"
        f"port = {server_port}\n"
        "\n[manifest]\n"
        f"path = {json.dumps(str(manifest_path))}\n"
        "\n[state]\n"
        f"directory = {json.dumps(str(state_directory))}\n"
        "\n[docker]\n"
        f"network = {json.dumps(network)}\n"
        f"stack_id = {json.dumps(stack_id)}\n"
        f"worker_port = {worker_port}\n"
        f"worker_host = {json.dumps(worker_host)}\n"
        f"startup_timeout_seconds = {startup_timeout_seconds!r}\n"
        f"health_poll_interval_seconds = {health_poll_interval_seconds!r}\n"
        f"health_check_interval_seconds = {health_check_interval_seconds!r}\n"
        f"health_failures_before_recreate = {health_failures_before_recreate}\n"
        f"idle_check_interval_seconds = {idle_check_interval_seconds!r}\n"
        f"stop_timeout_seconds = {stop_timeout_seconds!r}\n"
        f"lease_ttl_seconds = {lease_ttl_seconds!r}\n"
        f"request_timeout_seconds = {request_timeout_seconds!r}\n"
        f"{extra_docker_lines}"
        "\n[docker.images]\n"
        f"{image_lines}\n",
        encoding="utf-8",
    )
    secrets = root / "secrets.toml"
    write_secrets_file(
        secrets,
        keys=[{"label": "tests", "key": API_KEY}],
    )
    if internal_token != INTERNAL_TOKEN:
        secrets.write_text(
            secrets.read_text(encoding="utf-8").replace(INTERNAL_TOKEN, internal_token),
            encoding="utf-8",
        )

    paths: dict[str, Path] = {}
    parsed = load_supervisor_config(config, secrets)
    for entry in parsed.manifest.models:
        if entry.path is not None:
            paths[entry.id] = entry.path
    return SupervisorFiles(
        config=config,
        secrets=secrets,
        state=state_directory,
        manifest=manifest_path,
        model_paths=paths,
    )


class StaticAddressResolver:
    def __init__(self, address: str | Mapping[str, str]) -> None:
        self._address = address

    def resolve(self, model_id: str, container_name: str) -> str:
        if isinstance(self._address, str):
            return self._address
        return self._address[model_id]


class FakeDockerClient:
    """In-memory Docker Engine boundary for deterministic lifecycle tests."""

    def __init__(self) -> None:
        self._containers: dict[str, ContainerInfo] = {}
        self._specs: dict[str, ContainerSpec] = {}
        self._next_id = 1
        self.removed_ids: list[str] = []
        self.stopped_ids: list[str] = []
        self.create_requests: list[ContainerSpec] = []
        self.list_error: Exception | None = None
        self.create_error: Exception | None = None
        self.start_error: Exception | None = None

    @property
    def containers(self) -> dict[str, ContainerInfo]:
        return dict(self._containers)

    @property
    def specs(self) -> list[ContainerSpec]:
        return list(self.create_requests)

    def containers_for_model(self, model_id: str) -> list[ContainerInfo]:
        return [
            container
            for container in self._containers.values()
            if container.labels.get(LABEL_MODEL_ID) == model_id
        ]

    def specs_for_model(self, model_id: str) -> list[ContainerSpec]:
        return [
            spec
            for spec in self.create_requests
            if spec.labels.get(LABEL_MODEL_ID) == model_id
        ]

    def container_id_for_model(self, model_id: str) -> str | None:
        containers = self.containers_for_model(model_id)
        if not containers:
            return None
        return containers[-1].id

    def add_existing(self, container: ContainerInfo) -> None:
        self._containers[container.id] = container

    def simulate_crash(self, model_id: str) -> None:
        for container_id, container in list(self._containers.items()):
            if container.labels.get(LABEL_MODEL_ID) != model_id:
                continue
            self._containers[container_id] = ContainerInfo(
                id=container.id,
                name=container.name,
                image=container.image,
                labels=dict(container.labels),
                state="exited",
                status="exited",
                exit_code=137,
            )

    async def list_containers(
        self, *, labels: Mapping[str, str] | None = None
    ) -> list[ContainerInfo]:
        if self.list_error is not None:
            raise self.list_error
        result: list[ContainerInfo] = []
        for container in self._containers.values():
            if labels and any(
                container.labels.get(key) != value for key, value in labels.items()
            ):
                continue
            result.append(container)
        return result

    async def get_container(self, container_id: str) -> ContainerInfo | None:
        return self._containers.get(container_id)

    async def create_container(self, spec: ContainerSpec) -> ContainerInfo:
        if self.create_error is not None:
            raise self.create_error
        if any(container.name == spec.name for container in self._containers.values()):
            raise DockerError(f"container name already in use: {spec.name}")
        container_id = f"container-{self._next_id:04d}"
        self._next_id += 1
        info = ContainerInfo(
            id=container_id,
            name=spec.name,
            image=spec.image,
            labels=dict(spec.labels),
            state="created",
        )
        self._containers[container_id] = info
        self._specs[container_id] = spec
        self.create_requests.append(spec)
        return info

    async def start_container(self, container_id: str) -> None:
        if self.start_error is not None:
            raise self.start_error
        container = self._containers.get(container_id)
        if container is None:
            raise DockerError(f"container not found: {container_id}")
        self._containers[container_id] = ContainerInfo(
            id=container.id,
            name=container.name,
            image=container.image,
            labels=dict(container.labels),
            state="running",
        )

    async def stop_container(self, container_id: str, *, timeout: float = 10.0) -> None:
        self.stopped_ids.append(container_id)
        container = self._containers.get(container_id)
        if container is None:
            return
        self._containers[container_id] = ContainerInfo(
            id=container.id,
            name=container.name,
            image=container.image,
            labels=dict(container.labels),
            state="exited",
            status="exited",
        )

    async def remove_container(self, container_id: str, *, force: bool = True) -> None:
        self.removed_ids.append(container_id)
        self._containers.pop(container_id, None)
        self._specs.pop(container_id, None)


@contextmanager
def serve_app(app: FastAPI) -> Iterator[str]:
    port = free_port()
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="127.0.0.1",
            port=port,
            log_level="error",
            access_log=False,
        )
    )
    thread = threading.Thread(target=server.run, daemon=True, name="test-app")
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


def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 3.0,
    interval: float = 0.01,
    message: str = "condition not met",
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    if not predicate():
        raise AssertionError(message)


async def async_wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 3.0,
    interval: float = 0.01,
    message: str = "condition not met",
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(interval)
    if not predicate():
        raise AssertionError(message)


def orphan_container(
    container_id: str,
    *,
    model_id: str,
    stack_id: str = "test-stack",
    managed: bool = True,
    name: str | None = None,
) -> ContainerInfo:
    labels: dict[str, str] = {}
    if managed:
        labels = {
            LABEL_MANAGED: "true",
            LABEL_STACK: stack_id,
            LABEL_MODEL_ID: model_id,
        }
    return ContainerInfo(
        id=container_id,
        name=name or f"container-{container_id}",
        image="asr/worker-fake:0.1.0",
        labels=labels,
        state="running",
    )


def make_spec_without_device_requests() -> ContainerSpec:
    return ContainerSpec(
        name="worker",
        image="asr/worker-fake:0.1.0",
        labels={LABEL_MANAGED: "true"},
        mounts=(ContainerMount(source="/models/x", target="/models/x", read_only=True),),
        device_requests=(
            ContainerDeviceRequest(driver="nvidia", device_ids=("0",)),
        ),
    )
