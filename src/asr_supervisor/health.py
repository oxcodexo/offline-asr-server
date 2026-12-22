"""Worker health probing and address resolution seams."""

from __future__ import annotations

from typing import Protocol

import httpx


class WorkerHealthProbe(Protocol):
    async def check(self, address: str, *, internal_token: str, timeout: float) -> bool: ...


class HttpWorkerHealthProbe:
    async def check(self, address: str, *, internal_token: str, timeout: float) -> bool:
        headers = {"Authorization": f"Bearer {internal_token}"}
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout, connect=min(timeout, 2.0)),
                trust_env=False,
            ) as client:
                response = await client.get(f"{address.rstrip('/')}/health", headers=headers)
        except httpx.HTTPError:
            return False
        if response.status_code != 200:
            return False
        try:
            payload = response.json()
        except ValueError:
            return False
        return isinstance(payload, dict) and payload.get("status") == "ok"


class WorkerAddressResolver(Protocol):
    def resolve(self, model_id: str, container_name: str) -> str: ...


class DockerWorkerAddressResolver:
    """Resolve a worker address over the private Docker network."""

    def __init__(self, port: int) -> None:
        self._port = port

    def resolve(self, model_id: str, container_name: str) -> str:
        return f"http://{container_name}:{self._port}"


__all__ = [
    "DockerWorkerAddressResolver",
    "HttpWorkerHealthProbe",
    "WorkerAddressResolver",
    "WorkerHealthProbe",
]
