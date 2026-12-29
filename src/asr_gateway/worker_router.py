"""Gateway-side worker routing seams."""

from __future__ import annotations

import logging
from typing import Protocol

from asr_contracts.supervisor import CatalogSyncResponse, SupervisorWorkerStatus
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

    async def list_workers(
        self, request_id: str | None = None
    ) -> list[SupervisorWorkerStatus]: ...

    async def preload_worker(
        self, model: ModelEntry, request_id: str | None = None
    ) -> SupervisorWorkerStatus: ...

    async def unload_worker(
        self, model: ModelEntry, request_id: str | None = None
    ) -> SupervisorWorkerStatus: ...

    async def sync_catalog(
        self,
        generation: int,
        manifest: dict[str, object],
        *,
        reason: str | None = None,
        request_id: str | None = None,
    ) -> CatalogSyncResponse: ...


class SupervisorWorkerRouter:
    def __init__(self, client: SupervisorClient) -> None:
        self._client = client
        self.gateway_state: object | None = None

    async def acquire(self, model: ModelEntry, request_id: str) -> WorkerRoute:
        return await self._client.ensure_worker(model.id, request_id)

    async def release(self, model: ModelEntry, route: WorkerRoute, request_id: str) -> None:
        if route.lease_id is None:
            return
        try:
            await self._client.release_worker(model.id, route.lease_id, request_id=request_id)
        except SupervisorUnavailable as exc:
            logger.warning(
                "worker.lease.release_failed",
                extra={
                    "event": "worker.lease.release_failed",
                    "model_id": model.id,
                    "request_id": request_id,
                    "error": str(exc),
                },
            )

    async def control_plane_readiness(self) -> ControlPlaneHealth:
        return await self._client.readiness()

    async def list_workers(
        self, request_id: str | None = None
    ) -> list[SupervisorWorkerStatus]:
        return await self._client.list_workers(request_id=request_id)

    async def preload_worker(
        self, model: ModelEntry, request_id: str | None = None
    ) -> SupervisorWorkerStatus:
        return await self._client.preload_worker(model.id, request_id=request_id)

    async def unload_worker(
        self, model: ModelEntry, request_id: str | None = None
    ) -> SupervisorWorkerStatus:
        return await self._client.unload_worker(model.id, request_id=request_id)

    async def sync_catalog(
        self,
        generation: int,
        manifest: dict[str, object],
        *,
        reason: str | None = None,
        request_id: str | None = None,
    ) -> CatalogSyncResponse:
        return await self._client.sync_catalog(
            generation,
            manifest,
            reason=reason,
            request_id=request_id,
        )


class StaticWorkerRouter:
    """Legacy direct-URL routing used when no supervisor is configured."""

    def __init__(self) -> None:
        self.gateway_state: object | None = None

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

    async def list_workers(
        self, request_id: str | None = None
    ) -> list[SupervisorWorkerStatus]:
        return []

    async def preload_worker(
        self, model: ModelEntry, request_id: str | None = None
    ) -> SupervisorWorkerStatus:
        raise WorkerStartupFailed(
            "the supervisor is not configured; start the model through a request",
            code="worker_unavailable",
        )

    async def unload_worker(
        self, model: ModelEntry, request_id: str | None = None
    ) -> SupervisorWorkerStatus:
        raise WorkerStartupFailed(
            "the supervisor is not configured; workers are managed externally",
            code="worker_unavailable",
        )

    async def sync_catalog(
        self,
        generation: int,
        manifest: dict[str, object],
        *,
        reason: str | None = None,
        request_id: str | None = None,
    ) -> CatalogSyncResponse:
        raw_models = manifest.get("models", [])
        models = raw_models if isinstance(raw_models, list) else []
        return CatalogSyncResponse(
            generation=generation,
            accepted=True,
            enabled_models=[
                str(item["id"])
                for item in models
                if isinstance(item, dict)
                and item.get("enabled") is True
                and isinstance(item.get("id"), str)
            ],
        )


__all__ = [
    "StaticWorkerRouter",
    "SupervisorWorkerRouter",
    "WorkerRouter",
    "WorkerStartupFailed",
]
