"""Cancellation- and timeout-aware worker call used by the scheduler."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable
from typing import TypeVar

from asr_contracts import WorkerTranscribeRequest, WorkerTranscribeResponse
from asr_gateway.manifest import ModelEntry
from asr_gateway.metrics import Metrics
from asr_gateway.supervisor_client import WorkerRoute
from asr_gateway.worker_client import WorkerClient
from asr_gateway.worker_router import WorkerRouter

T = TypeVar("T")

logger = logging.getLogger("asr_gateway.worker_call")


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
        metrics: Metrics | None = None,
    ) -> None:
        self._router = router
        self._client = client
        self._model = model
        self._request = request
        self._request_id = request_id
        self._on_route = on_route
        self._metrics = metrics
        self._route: WorkerRoute | None = None

    async def prepare(self) -> None:
        started = time.perf_counter()
        acquire_task = asyncio.create_task(
            self._router.acquire(self._model, self._request_id),
            name=f"asr-worker-acquire-{self._request_id}",
        )
        try:
            route = await asyncio.shield(acquire_task)
        except asyncio.CancelledError:
            # The supervisor may still issue a lease after the HTTP request is
            # cancelled. Keep acquisition alive briefly so that lease can be
            # released rather than waiting for its TTL to expire.
            self._schedule_late_release(acquire_task)
            raise
        except Exception:
            if self._metrics is not None:
                self._metrics.record_worker_call_failure(self._model.id)
            raise
        self._route = route
        duration_seconds = time.perf_counter() - started
        if route.started and self._metrics is not None:
            self._metrics.record_cold_start(self._model.id, duration_seconds)
        if route.started:
            logger.info(
                "worker.cold_started",
                extra={
                    "event": "worker.cold_started",
                    "model_id": self._model.id,
                    "worker_id": route.worker_id,
                    "request_id": self._request_id,
                    "duration_ms": round(duration_seconds * 1000, 3),
                },
            )
        if self._on_route is not None:
            self._on_route(route)

    def _schedule_late_release(self, acquire_task: asyncio.Task[WorkerRoute]) -> None:
        async def release_when_acquired() -> None:
            try:
                route = await acquire_task
            except (Exception, asyncio.CancelledError):
                return
            try:
                await self._router.release(self._model, route, self._request_id)
            except Exception:
                logger.exception(
                    "worker.late_release_failed",
                    extra={
                        "event": "worker.late_release_failed",
                        "model_id": self._model.id,
                        "request_id": self._request_id,
                    },
                )

        asyncio.create_task(
            release_when_acquired(),
            name=f"asr-worker-late-release-{self._request_id}",
        )

    async def execute(self) -> WorkerTranscribeResponse:
        route = self._route
        if route is None:
            raise RuntimeError("worker call executed before route acquisition")
        try:
            return await self._client.transcribe(
                self._model, self._request, base_url=route.address
            )
        except Exception:
            if self._metrics is not None:
                self._metrics.record_worker_call_failure(self._model.id)
            raise

    async def release(self) -> None:
        route = self._route
        if route is None:
            return
        self._route = None
        await self._router.release(self._model, route, self._request_id)


__all__ = ["WorkerCall"]
