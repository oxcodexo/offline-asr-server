"""Cancellation- and timeout-aware worker call used by the scheduler."""

from __future__ import annotations

from collections.abc import Callable
from typing import TypeVar

from asr_contracts import WorkerTranscribeRequest, WorkerTranscribeResponse
from asr_gateway.manifest import ModelEntry
from asr_gateway.supervisor_client import WorkerRoute
from asr_gateway.worker_client import WorkerClient
from asr_gateway.worker_router import WorkerRouter

T = TypeVar("T")


class WorkerCall:
    """Acquire a worker route, invoke the worker, and always release the lease."""

    def __init__(
        self,
        *,
        router: WorkerRouter,
        client: WorkerClient,
        model: ModelEntry,
        request: WorkerTranscribeRequest,
        request_id: str,
        on_route: Callable[[WorkerRoute], None] | None = None,
    ) -> None:
        self._router = router
        self._client = client
        self._model = model
        self._request = request
        self._request_id = request_id
        self._on_route = on_route
        self._route: WorkerRoute | None = None

    async def prepare(self) -> None:
        route = await self._router.acquire(self._model, self._request_id)
        self._route = route
        if self._on_route is not None:
            self._on_route(route)

    async def execute(self) -> WorkerTranscribeResponse:
        route = self._route
        if route is None:
            raise RuntimeError("worker call executed before route acquisition")
        return await self._client.transcribe(
            self._model, self._request, base_url=route.address
        )

    async def release(self) -> None:
        route = self._route
        if route is None:
            return
        self._route = None
        await self._router.release(self._model, route, self._request_id)


__all__ = ["WorkerCall"]
