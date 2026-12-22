"""Docker Engine HTTP boundary used by the supervisor.

The supervisor only needs a small subset of the Docker API: list and inspect
managed containers, create a worker container, start it, stop it, and remove it.
Isolating that surface behind a protocol keeps the default tests free of Docker.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import httpx

LABEL_MANAGED = "asr.managed"
LABEL_STACK = "asr.stack"
LABEL_MODEL_ID = "asr.model-id"
LABEL_WORKER_ID = "asr.worker-id"
LABEL_ADAPTER = "asr.adapter"
LABEL_RUNTIME = "asr.runtime"


class DockerError(Exception):
    """A Docker Engine API request failed."""


@dataclass(frozen=True)
class ContainerMount:
    source: str
    target: str
    read_only: bool = True


@dataclass(frozen=True)
class ContainerDeviceRequest:
    driver: str
    device_ids: tuple[str, ...]
    capabilities: tuple[tuple[str, ...], ...] = (("gpu",),)


@dataclass(frozen=True)
class ContainerSpec:
    name: str
    image: str
    labels: Mapping[str, str]
    env: Mapping[str, str] = field(default_factory=dict)
    mounts: tuple[ContainerMount, ...] = ()
    device_requests: tuple[ContainerDeviceRequest, ...] = ()
    network: str = "asr_internal"
    port: int = 9002
    host: str = "0.0.0.0"
    command: tuple[str, ...] = ()


@dataclass(frozen=True)
class ContainerInfo:
    id: str
    name: str
    image: str
    labels: dict[str, str]
    state: str
    status: str = ""
    exit_code: int | None = None


class DockerClient(Protocol):
    async def list_containers(
        self, *, labels: Mapping[str, str] | None = None
    ) -> list[ContainerInfo]: ...

    async def get_container(self, container_id: str) -> ContainerInfo | None: ...

    async def create_container(self, spec: ContainerSpec) -> ContainerInfo: ...

    async def start_container(self, container_id: str) -> None: ...

    async def stop_container(self, container_id: str, *, timeout: float = 10.0) -> None: ...

    async def remove_container(self, container_id: str, *, force: bool = True) -> None: ...


def build_create_payload(spec: ContainerSpec) -> dict[str, Any]:
    """Render a container spec as a Docker Engine ``create`` request body."""

    binds = [
        f"{mount.source}:{mount.target}:{'ro' if mount.read_only else 'rw'}"
        for mount in spec.mounts
    ]
    host_config: dict[str, Any] = {
        "Binds": binds,
        "NetworkMode": spec.network,
        "RestartPolicy": {"Name": "no"},
        "AutoRemove": False,
    }
    if spec.device_requests:
        host_config["DeviceRequests"] = [
            {
                "Driver": request.driver,
                "Count": len(request.device_ids),
                "DeviceIDs": list(request.device_ids),
                "Capabilities": [list(capability) for capability in request.capabilities],
            }
            for request in spec.device_requests
        ]

    payload: dict[str, Any] = {
        "Image": spec.image,
        "Env": [f"{key}={value}" for key, value in sorted(spec.env.items())],
        "Labels": dict(spec.labels),
        "ExposedPorts": {f"{spec.port}/tcp": {}},
        "HostConfig": host_config,
        "NetworkingConfig": {"EndpointsConfig": {spec.network: {"Aliases": [spec.name]}}},
    }
    if spec.command:
        payload["Cmd"] = list(spec.command)
    return payload


class HttpDockerClient:
    """Docker Engine client speaking HTTP over a Unix domain socket."""

    def __init__(
        self,
        socket_path: Path,
        *,
        request_timeout_seconds: float = 30.0,
    ) -> None:
        self._socket_path = socket_path
        self._request_timeout_seconds = request_timeout_seconds

    def _transport(self) -> httpx.AsyncHTTPTransport:
        return httpx.AsyncHTTPTransport(uds=str(self._socket_path))

    async def _request(
        self,
        method: str,
        path: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        accepted: tuple[int, ...] = (200,),
    ) -> httpx.Response:
        timeout = httpx.Timeout(self._request_timeout_seconds, connect=5.0)
        try:
            async with httpx.AsyncClient(
                base_url="http://docker",
                transport=self._transport(),
                timeout=timeout,
                trust_env=False,
            ) as client:
                response = await client.request(method, path, params=params, json=json_body)
        except httpx.HTTPError as exc:
            raise DockerError(
                f"Docker API {method} {path} failed: {exc.__class__.__name__}"
            ) from exc
        if response.status_code not in accepted:
            raise DockerError(
                f"Docker API {method} {path} failed with HTTP {response.status_code}: "
                f"{_docker_error_message(response)}"
            )
        return response

    async def list_containers(
        self, *, labels: Mapping[str, str] | None = None
    ) -> list[ContainerInfo]:
        params: dict[str, Any] = {"all": "1"}
        if labels:
            filters = {"label": [f"{key}={value}" for key, value in labels.items()]}
            params["filters"] = json.dumps(filters)
        response = await self._request("GET", "/containers/json", params=params)
        try:
            payload = response.json()
        except ValueError as exc:
            raise DockerError("Docker API returned non-JSON container list") from exc
        if not isinstance(payload, list):
            raise DockerError("Docker API returned an invalid container list")
        containers: list[ContainerInfo] = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            names = item.get("Names") or []
            name = names[0].lstrip("/") if names else ""
            labels_value = item.get("Labels")
            containers.append(
                ContainerInfo(
                    id=str(item.get("Id", "")),
                    name=name,
                    image=str(item.get("Image", "")),
                    labels=dict(labels_value) if isinstance(labels_value, dict) else {},
                    state=str(item.get("State", "")),
                    status=str(item.get("Status", "")),
                )
            )
        return containers

    async def get_container(self, container_id: str) -> ContainerInfo | None:
        timeout = httpx.Timeout(self._request_timeout_seconds, connect=5.0)
        try:
            async with httpx.AsyncClient(
                base_url="http://docker",
                transport=self._transport(),
                timeout=timeout,
                trust_env=False,
            ) as client:
                response = await client.get(f"/containers/{container_id}/json")
        except httpx.HTTPError as exc:
            raise DockerError(f"Docker API GET container failed: {exc.__class__.__name__}") from exc
        if response.status_code == 404:
            return None
        if response.status_code != 200:
            raise DockerError(
                f"Docker API GET container {container_id} failed with HTTP "
                f"{response.status_code}: {_docker_error_message(response)}"
            )
        try:
            payload = response.json()
        except ValueError as exc:
            raise DockerError("Docker API returned non-JSON container inspect") from exc
        if not isinstance(payload, dict):
            raise DockerError("Docker API returned an invalid container inspect")
        raw_config = payload.get("Config")
        config: dict[str, object] = raw_config if isinstance(raw_config, dict) else {}
        raw_state = payload.get("State")
        state: dict[str, object] = raw_state if isinstance(raw_state, dict) else {}
        raw_labels = config.get("Labels")
        labels_value: dict[str, object] = raw_labels if isinstance(raw_labels, dict) else {}
        running = bool(state.get("Running", False))
        status = str(state.get("Status", ""))
        if not status:
            status = "running" if running else "exited"
        exit_code_value = state.get("ExitCode")
        exit_code = exit_code_value if isinstance(exit_code_value, int) else None
        return ContainerInfo(
            id=str(payload.get("Id", container_id)),
            name=str(payload.get("Name", "")).lstrip("/"),
            image=str(config.get("Image", "")),
            labels={str(key): str(value) for key, value in labels_value.items()},
            state=status or ("running" if running else "exited"),
            status=status,
            exit_code=exit_code,
        )

    async def create_container(self, spec: ContainerSpec) -> ContainerInfo:
        response = await self._request(
            "POST",
            "/containers/create",
            params={"name": spec.name},
            json_body=build_create_payload(spec),
            accepted=(201,),
        )
        try:
            payload = response.json()
        except ValueError as exc:
            raise DockerError("Docker API returned non-JSON create response") from exc
        container_id = payload.get("Id") if isinstance(payload, dict) else None
        if not isinstance(container_id, str) or not container_id:
            raise DockerError("Docker API create response did not include a container ID")
        return ContainerInfo(
            id=container_id,
            name=spec.name,
            image=spec.image,
            labels=dict(spec.labels),
            state="created",
        )

    async def start_container(self, container_id: str) -> None:
        await self._request(
            "POST",
            f"/containers/{container_id}/start",
            accepted=(204, 304),
        )

    async def stop_container(self, container_id: str, *, timeout: float = 10.0) -> None:
        await self._request(
            "POST",
            f"/containers/{container_id}/stop",
            params={"t": str(max(0, int(timeout)))},
            accepted=(204, 304, 404),
        )

    async def remove_container(self, container_id: str, *, force: bool = True) -> None:
        await self._request(
            "DELETE",
            f"/containers/{container_id}",
            params={"force": "1" if force else "0"},
            accepted=(204, 404),
        )


def _docker_error_message(response: httpx.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:200]
    if isinstance(payload, dict):
        message = payload.get("message")
        if isinstance(message, str):
            return message[:200]
    return response.text[:200]


__all__ = [
    "ContainerDeviceRequest",
    "ContainerInfo",
    "ContainerMount",
    "ContainerSpec",
    "DockerClient",
    "DockerError",
    "HttpDockerClient",
    "LABEL_ADAPTER",
    "LABEL_MANAGED",
    "LABEL_MODEL_ID",
    "LABEL_RUNTIME",
    "LABEL_STACK",
    "LABEL_WORKER_ID",
    "build_create_payload",
]
