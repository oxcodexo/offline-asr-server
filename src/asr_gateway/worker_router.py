"""Gateway-side worker routing seams."""

from __future__ import annotations

import logging
from typing import Protocol

from asr_gateway.manifest import ModelEntry
from asr_gateway.supervisor_client import (
    ControlPlaneHealth,
    SupervisorClient,
    SupervisorUnavailable,
    WorkerRoute,
    WorkerStartupFailed,
)

logger = logging.getLogger("asr_gateway.routing")


class WorkerRouter(Protocol):
    async def acquire(self, model: ModelEntry, request_id: str) -> WorkerRoute: ...

    async def release(self, model: ModelEntry, route: WorkerRoute, request_id: str) -> None: ...

    async def control_plane_readiness(self) -> ControlPlaneHealth: ...


class SupervisorWorkerRouter:
    def __init__(self, client: SupervisorClient) -> None:
        self._client = client

    async def acquire(self, model: ModelEntry, request_id: str) -> WorkerRoute:
        return await self._client.ensure_worker(model.id, request_id)

    async def release(self, model: ModelEntry, route: WorkerRoute, request_id: str) -> None:
        if route.lease_id is None:
            return
        try:
            await self._client.release_worker(model.id, route.lease_id, request_id=request_id)
        except SupervisorUnavailable as exc:
            logger.warning(
                "worker lease release failed",
                extra={
                    "event": "worker.lease.release_failed",
                    "model_id": model.id,
                    "request_id": request_id,
                    "error": str(exc),
                },
            )

    async def control_plane_readiness(self) -> ControlPlaneHealth:
        return await self._client.readiness()


class StaticWorkerRouter:
    """Legacy direct-URL routing used when no supervisor is configured."""

    async def acquire(self, model: ModelEntry, request_id: str) -> WorkerRoute:
        if model.worker_url is None:
            raise WorkerStartupFailed(
                f"model {model.id!r} has no worker endpoint and no supervisor is configured",
                code="worker_unavailable",
            )
        return WorkerRoute(
            model_id=model.id,
            address=model.worker_base_url,
            worker_id=model.id,
            container_id=None,
            lease_id=None,
        )

    async def release(self, model: ModelEntry, route: WorkerRoute, request_id: str) -> None:
        return None

    async def control_plane_readiness(self) -> ControlPlaneHealth:
        return ControlPlaneHealth(ready=True, detail="supervisor not configured")


__all__ = [
    "StaticWorkerRouter",
    "SupervisorWorkerRouter",
    "WorkerRouter",
    "WorkerStartupFailed",
]
