"""Dynamic worker lifecycle management."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field

from asr_contracts.supervisor import (
    EnsureWorkerResponse,
    SupervisorReadiness,
    SupervisorWorkerStatus,
    WorkerState,
)
from asr_gateway.manifest import ADAPTERS, Manifest, ModelEntry, ModelRegistry
from asr_supervisor.config import SupervisorConfig
from asr_supervisor.docker import (
    LABEL_MANAGED,
    LABEL_MODEL_ID,
    LABEL_STACK,
    ContainerInfo,
    DockerClient,
    DockerError,
)
from asr_supervisor.health import WorkerAddressResolver, WorkerHealthProbe
from asr_supervisor.worker_spec import build_worker_container_spec, worker_id_for

logger = logging.getLogger("asr_supervisor.manager")
COMPONENT = "supervisor"


class WorkerNotFoundError(Exception):
    """The requested model ID is unknown or disabled in the manifest."""


class WorkerStartupError(Exception):
    """A worker container could not be started or became healthy in time."""

    def __init__(self, model_id: str, message: str, *, code: str = "worker_startup_failed") -> None:
        super().__init__(message)
        self.model_id = model_id
        self.message = message
        self.code = code


@dataclass
class _WorkerRecord:
    model: ModelEntry
    worker_id: str
    runtime: str
    state: WorkerState = "stopped"
    container_id: str | None = None
    address: str | None = None
    leases: dict[str, float] = field(default_factory=dict)
    last_used_at: float | None = None
    started_at: float | None = None
    last_error: str | None = None
    health_failures: int = 0


class WorkerManager:
    def __init__(
        self,
        config: SupervisorConfig,
        *,
        docker: DockerClient,
        health: WorkerHealthProbe,
        address_resolver: WorkerAddressResolver,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._config = config
        self._settings = config.settings
        self._docker = docker
        self._health = health
        self._address_resolver = address_resolver
        self._clock = clock
        self._sleep = sleep
        self._lock = asyncio.Lock()
        self._registry = ModelRegistry(config.manifest.models)
        self._records: dict[str, _WorkerRecord] = {}
        for entry in config.manifest.models:
            if not entry.enabled:
                continue
            runtime = ADAPTERS[entry.adapter].runtime
            self._records[entry.id] = _WorkerRecord(
                model=entry,
                worker_id=worker_id_for(self._settings.docker.stack_id, entry.id),
                runtime=runtime,
            )
        self._start_tasks: dict[str, asyncio.Task[None]] = {}
        self._stop_tasks: dict[str, asyncio.Task[None]] = {}
        self._maintenance_task: asyncio.Task[None] | None = None
        self._started = False
        self._shutting_down = False
        self._docker_degraded = False

    @property
    def started(self) -> bool:
        return self._started

    def _resolve(self, reference: str) -> _WorkerRecord:
        model = self._registry.resolve(reference)
        if model is None:
            raise WorkerNotFoundError(f"model {reference!r} does not exist or is not enabled")
        return self._records[model.id]

    # -- lifecycle control -------------------------------------------------

    async def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._shutting_down = False
        await self._reap_orphans()
        self._maintenance_task = asyncio.create_task(
            self._maintenance_loop(), name="asr-supervisor-maintenance"
        )
        for record in self._records.values():
            if record.model.preload:
                await self._schedule_start(record, request_id=None, reason="preload")

    async def stop(self) -> None:
        if not self._started:
            return
        self._shutting_down = True
        if self._maintenance_task is not None:
            self._maintenance_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._maintenance_task
            self._maintenance_task = None
        for task in list(self._start_tasks.values()):
            task.cancel()
        if self._start_tasks:
            await asyncio.gather(*self._start_tasks.values(), return_exceptions=True)
        for task in list(self._stop_tasks.values()):
            task.cancel()
        if self._stop_tasks:
            await asyncio.gather(*self._stop_tasks.values(), return_exceptions=True)
        async with self._lock:
            remaining = [
                record
                for record in self._records.values()
                if record.state in {"running", "starting", "unhealthy"}
                or record.container_id is not None
            ]
        for record in remaining:
            async with self._lock:
                record.state = "stopping"
            await self._remove_model_containers(record, reason="shutdown")
            async with self._lock:
                record.state = "stopped"
                record.container_id = None
                record.address = None
                record.leases.clear()
                record.last_error = None
        self._started = False

    async def ensure_worker(
        self,
        reference: str,
        *,
        request_id: str | None = None,
        lease_ttl_seconds: float | None = None,
    ) -> EnsureWorkerResponse:
        record = self._resolve(reference)
        model_id = record.model.id
        lease_ttl = (
            lease_ttl_seconds
            if lease_ttl_seconds is not None
            else self._settings.docker.lease_ttl_seconds
        )
        while True:
            created = False
            wait_task: asyncio.Task[None] | None = None
            async with self._lock:
                if self._shutting_down:
                    raise WorkerStartupError(
                        model_id,
                        "supervisor is shutting down",
                        code="supervisor_shutting_down",
                    )
                if record.state == "running" and record.address is not None:
                    return self._lease(record, lease_ttl, started=False)
                if record.state == "stopping":
                    wait_task = self._stop_tasks.get(model_id)
                    if wait_task is None:
                        record.state = "stopped"
                        record.container_id = None
                        record.address = None
                else:
                    wait_task = self._start_tasks.get(model_id)
                    if wait_task is None:
                        record.state = "starting"
                        record.last_error = None
                        wait_task = self._create_start_task(
                            record, request_id=request_id, reason="request"
                        )
                        created = True
            if wait_task is None:
                await asyncio.sleep(0)
                continue
            try:
                await asyncio.shield(wait_task)
            except WorkerStartupError:
                raise
            except asyncio.CancelledError:
                if wait_task.cancelled():
                    if record.state in {"stopping", "stopped"}:
                        await asyncio.sleep(0)
                        continue
                    raise WorkerStartupError(model_id, "worker startup was cancelled") from None
                raise
            async with self._lock:
                if record.state == "running" and record.address is not None:
                    return self._lease(record, lease_ttl, started=created)

    async def release_worker(self, reference: str, lease_id: str) -> int:
        record = self._resolve(reference)
        async with self._lock:
            removed = record.leases.pop(lease_id, None) is not None
            if removed:
                record.last_used_at = self._clock()
            return len(record.leases)

    async def preload_worker(
        self, reference: str, *, request_id: str | None = None
    ) -> SupervisorWorkerStatus:
        """Start a stopped/unhealthy model without taking a request lease."""

        record = self._resolve(reference)
        model_id = record.model.id
        while True:
            wait_task: asyncio.Task[None] | None = None
            async with self._lock:
                if self._shutting_down:
                    raise WorkerStartupError(
                        model_id,
                        "supervisor is shutting down",
                        code="supervisor_shutting_down",
                    )
                if record.state == "running" and record.address is not None:
                    return self._status(record)
                if record.state == "stopping":
                    wait_task = self._stop_tasks.get(model_id)
                    if wait_task is None:
                        record.state = "stopped"
                        record.container_id = None
                        record.address = None
                else:
                    wait_task = self._start_tasks.get(model_id)
                    if wait_task is None:
                        record.state = "starting"
                        record.last_error = None
                        wait_task = self._create_start_task(
                            record, request_id=request_id, reason="admin_preload"
                        )
            if wait_task is None:
                await asyncio.sleep(0)
                continue
            try:
                await asyncio.shield(wait_task)
            except asyncio.CancelledError:
                if wait_task.cancelled():
                    if record.state in {"stopping", "stopped"}:
                        await asyncio.sleep(0)
                        continue
                    raise WorkerStartupError(
                        model_id, "worker startup was cancelled"
                    ) from None
                raise

    async def apply_catalog(self, manifest: Manifest) -> list[str]:
        """Reconcile workers with a new validated model catalog.

        Disabled, removed, or changed models are drained and stopped before the
        new registry is installed. New or changed preload models are started.
        """

        desired = {
            entry.id: entry
            for entry in manifest.models
            if entry.enabled
        }
        async with self._lock:
            snapshot = list(self._records.values())
        to_remove: list[_WorkerRecord] = []
        for record in snapshot:
            model_id = record.model.id
            wanted = desired.get(model_id)
            if wanted is None or wanted != record.model:
                to_remove.append(record)
        for record in to_remove:
            # A stop may already be in flight from maintenance or admin action.
            try:
                async with self._lock:
                    stop_task = self._stop_tasks.get(record.model.id)
                if stop_task is None:
                    stop_task = await self._schedule_stop(
                        record, request_id=None, reason="catalog_sync"
                    )
                await asyncio.shield(stop_task)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "worker.catalog_stop_failed",
                    extra={
                        "event": "worker.catalog_stop_failed",
                        "component": COMPONENT,
                        "model_id": record.model.id,
                    },
                )
                raise

        new_records: dict[str, _WorkerRecord] = {}
        unchanged_ids = {
            record.model.id
            for record in snapshot
            if record.model.id in desired
            and desired[record.model.id] == record.model
            and record not in to_remove
        }
        async with self._lock:
            for record in snapshot:
                if record.model.id in unchanged_ids:
                    new_records[record.model.id] = record
            for model_id, entry in desired.items():
                if model_id in new_records:
                    continue
                runtime = ADAPTERS[entry.adapter].runtime
                new_records[model_id] = _WorkerRecord(
                    model=entry,
                    worker_id=worker_id_for(self._settings.docker.stack_id, model_id),
                    runtime=runtime,
                )
            self._registry = ModelRegistry(manifest.models)
            self._records = new_records
        started_ids: list[str] = []
        for model_id, entry in desired.items():
            if model_id not in unchanged_ids and entry.preload:
                await self._schedule_start(
                    new_records[model_id], request_id=None, reason="preload"
                )
            started_ids.append(model_id)
        return started_ids

    async def stop_worker(
        self, reference: str, *, request_id: str | None = None
    ) -> SupervisorWorkerStatus:
        return await self._stop_worker(reference, request_id=request_id, reason="request")

    async def unload_worker(
        self, reference: str, *, request_id: str | None = None
    ) -> SupervisorWorkerStatus:
        return await self._stop_worker(reference, request_id=request_id, reason="unload")

    async def _stop_worker(
        self,
        reference: str,
        *,
        request_id: str | None,
        reason: str,
    ) -> SupervisorWorkerStatus:
        record = self._resolve(reference)
        model_id = record.model.id
        async with self._lock:
            if (
                record.state == "stopped"
                and model_id not in self._start_tasks
                and model_id not in self._stop_tasks
                and record.container_id is None
                and not record.leases
            ):
                return self._status(record)
        stop_task = await self._schedule_stop(
            record, request_id=request_id, reason=reason
        )
        try:
            await asyncio.shield(stop_task)
        except asyncio.CancelledError:
            if not stop_task.cancelled():
                raise
        return self._status(record)

    def status(self, reference: str) -> SupervisorWorkerStatus:
        return self._status(self._resolve(reference))

    def statuses(self) -> list[SupervisorWorkerStatus]:
        return [self._status(record) for record in self._records.values()]

    def readiness(self) -> SupervisorReadiness:
        unhealthy = [
            record.model.id for record in self._records.values() if record.state == "unhealthy"
        ]
        return SupervisorReadiness(
            status=(
                "degraded"
                if unhealthy or not self._started or self._docker_degraded
                else "ok"
            ),
            unhealthy_models=unhealthy,
        )

    # -- maintenance -------------------------------------------------------

    async def maintenance_tick(self, *, run_health: bool = True, run_idle: bool = True) -> None:
        now = self._clock()
        async with self._lock:
            for record in self._records.values():
                self._prune_expired_leases(record, now)
            running = [record for record in self._records.values() if record.state == "running"]
        if run_health:
            for record in running:
                await self._check_running(record)
            async with self._lock:
                unhealthy = [
                    record
                    for record in self._records.values()
                    if record.state == "unhealthy" and not self._shutting_down
                ]
            for record in unhealthy:
                await self._schedule_start(
                    record, request_id=None, reason="unhealthy_retry"
                )
        if run_idle:
            now = self._clock()
            to_stop: list[_WorkerRecord] = []
            async with self._lock:
                for record in self._records.values():
                    if record.state != "running" or record.model.preload:
                        continue
                    if record.leases:
                        continue
                    last = record.last_used_at or record.started_at
                    if last is None:
                        continue
                    if now - last >= record.model.idle_ttl_seconds:
                        to_stop.append(record)
            stop_tasks = [
                await self._schedule_stop(record, request_id=None, reason="idle")
                for record in to_stop
            ]
            if stop_tasks:
                await asyncio.gather(
                    *(asyncio.shield(task) for task in stop_tasks),
                    return_exceptions=True,
                )

    async def _maintenance_loop(self) -> None:
        settings = self._settings.docker
        health_interval = settings.health_check_interval_seconds
        idle_interval = settings.idle_check_interval_seconds
        tick_interval = min(health_interval, idle_interval)
        now = self._clock()
        next_health = now + health_interval
        next_idle = now + idle_interval
        while True:
            await asyncio.sleep(tick_interval)
            now = self._clock()
            run_health = now >= next_health
            run_idle = now >= next_idle
            if not (run_health or run_idle):
                continue
            if run_health:
                next_health = now + health_interval
            if run_idle:
                next_idle = now + idle_interval
            try:
                await self.maintenance_tick(run_health=run_health, run_idle=run_idle)
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "supervisor maintenance tick failed",
                    extra={
                        "event": "supervisor.maintenance_failed",
                        "component": COMPONENT,
                    },
                )

    async def _check_running(self, record: _WorkerRecord) -> None:
        if record.container_id is None or record.address is None:
            await self._schedule_recreate(record, reason="missing_container")
            return
        try:
            container = await self._docker.get_container(record.container_id)
        except DockerError as exc:
            self._docker_degraded = True
            logger.warning(
                "worker inspect failed",
                extra={
                    "event": "worker.inspect_failed",
                    "component": COMPONENT,
                    "model_id": record.model.id,
                    "worker_id": record.worker_id,
                    "error": str(exc),
                },
            )
            return
        self._docker_degraded = False
        if container is None or container.state != "running":
            logger.warning(
                "worker container crashed",
                extra={
                    "event": "worker.crashed",
                    "component": COMPONENT,
                    "model_id": record.model.id,
                    "worker_id": record.worker_id,
                    "container_id": record.container_id,
                    "error_code": "worker_crashed",
                },
            )
            await self._schedule_recreate(record, reason="crashed")
            return
        healthy = await self._health.check(
            record.address,
            internal_token=self._config.internal_token,
            timeout=self._settings.docker.request_timeout_seconds,
        )
        if healthy:
            record.health_failures = 0
            return
        record.health_failures += 1
        if record.health_failures >= self._settings.docker.health_failures_before_recreate:
            logger.warning(
                "worker became unhealthy",
                extra={
                    "event": "worker.unhealthy",
                    "component": COMPONENT,
                    "model_id": record.model.id,
                    "worker_id": record.worker_id,
                    "container_id": record.container_id,
                    "error_code": "worker_unhealthy",
                },
            )
            await self._schedule_recreate(record, reason="unhealthy")

    async def _schedule_recreate(self, record: _WorkerRecord, *, reason: str) -> None:
        model_id = record.model.id
        async with self._lock:
            if self._shutting_down or record.state != "running":
                return
            if model_id in self._start_tasks:
                return
            record.state = "starting"
            record.last_error = None
            self._create_start_task(
                record,
                request_id=None,
                reason=reason,
                log_recreate=True,
            )

    # -- start/stop internals ---------------------------------------------

    def _create_start_task(
        self,
        record: _WorkerRecord,
        *,
        request_id: str | None,
        reason: str,
        log_recreate: bool = False,
    ) -> asyncio.Task[None]:
        model_id = record.model.id
        task = asyncio.create_task(
            self._start_worker(
                record,
                request_id=request_id,
                reason=reason,
                log_recreate=log_recreate,
            )
        )
        self._start_tasks[model_id] = task

        def _done(completed: asyncio.Task[None]) -> None:
            if self._start_tasks.get(model_id) is completed:
                self._start_tasks.pop(model_id, None)
            if not completed.cancelled():
                completed.exception()

        task.add_done_callback(_done)
        return task

    async def _schedule_start(
        self, record: _WorkerRecord, *, request_id: str | None, reason: str
    ) -> asyncio.Task[None]:
        model_id = record.model.id
        async with self._lock:
            existing = self._start_tasks.get(model_id)
            if existing is not None and not existing.done():
                return existing
            record.state = "starting"
            record.last_error = None
            return self._create_start_task(record, request_id=request_id, reason=reason)

    async def _start_worker(
        self,
        record: _WorkerRecord,
        *,
        request_id: str | None,
        reason: str,
        log_recreate: bool = False,
    ) -> None:
        model = record.model
        model_id = model.id
        started_at = self._clock()
        log_extra: dict[str, object] = {
            "component": COMPONENT,
            "worker_id": record.worker_id,
            "model_id": model_id,
            "adapter": model.adapter,
            "request_id": request_id,
        }
        starting_event = (
            "worker.container.recreating" if log_recreate else "worker.container.starting"
        )
        logger.info(
            starting_event,
            extra={
                **log_extra,
                "event": starting_event,
                "reason": reason,
                "gpu_ids": ",".join(str(gpu_id) for gpu_id in model.gpu_ids),
            },
        )
        try:
            image = self._settings.image_for_adapter(model.adapter)
            if image is None:
                raise WorkerStartupError(
                    model_id,
                    f"adapter {model.adapter!r} has no image in the supervisor allowlist",
                    code="image_not_allowed",
                )
            await self._remove_model_containers(record, reason="restart")
            spec = build_worker_container_spec(
                model,
                image=image,
                stack_id=self._settings.docker.stack_id,
                network=self._settings.docker.network,
                state_directory=self._config.state_directory,
                worker_port=self._settings.docker.worker_port,
                worker_host=self._settings.docker.worker_host,
                internal_token=self._config.internal_token,
            )
            container = await self._docker.create_container(spec)
            record.container_id = container.id
            await self._docker.start_container(container.id)
            self._docker_degraded = False
            address = self._address_resolver.resolve(model_id, container.name or spec.name)
            timeout = self._settings.docker.startup_timeout_seconds
            deadline = self._clock() + timeout
            poll_interval = self._settings.docker.health_poll_interval_seconds
            request_timeout = self._settings.docker.request_timeout_seconds
            while True:
                current = await self._docker.get_container(container.id)
                if current is None or current.state != "running":
                    state_name = current.state if current is not None else "missing"
                    raise WorkerStartupError(
                        model_id,
                        f"worker container for model {model_id!r} exited during startup "
                        f"(state={state_name!r})",
                        code="worker_exited",
                    )
                remaining = max(0.0, deadline - self._clock())
                probe_timeout = max(0.05, min(request_timeout, remaining or 0.05))
                healthy = await self._health.check(
                    address,
                    internal_token=self._config.internal_token,
                    timeout=probe_timeout,
                )
                if healthy:
                    break
                if self._clock() >= deadline:
                    raise WorkerStartupError(
                        model_id,
                        f"worker for model {model_id!r} did not become healthy within {timeout:g}s",
                        code="worker_startup_timeout",
                    )
                await self._sleep(min(poll_interval, max(0.0, deadline - self._clock())))
            async with self._lock:
                record.address = address
                record.state = "running"
                record.last_error = None
                record.health_failures = 0
                record.started_at = self._clock()
                record.last_used_at = self._clock()
            duration_ms = round((self._clock() - started_at) * 1000, 3)
            logger.info(
                "worker.container.started",
                extra={
                    **log_extra,
                    "event": "worker.container.started",
                    "reason": reason,
                    "address": address,
                    "container_id": record.container_id,
                    "duration_ms": duration_ms,
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error = (
                exc
                if isinstance(exc, WorkerStartupError)
                else WorkerStartupError(model_id, str(exc))
            )
            await self._mark_start_failed(record, error, log_extra, started_at)
            if error is exc:
                raise error from None
            raise error from exc

    async def _mark_start_failed(
        self,
        record: _WorkerRecord,
        error: WorkerStartupError,
        log_extra: dict[str, object],
        started_at: float,
    ) -> None:
        await self._remove_model_containers(record, reason="startup_failed")
        async with self._lock:
            record.state = "unhealthy"
            record.last_error = error.message
            record.address = None
            record.container_id = None
            record.health_failures = 0
        duration_ms = round((self._clock() - started_at) * 1000, 3)
        logger.error(
            "worker.container.startup_failed",
            extra={
                **log_extra,
                "event": "worker.container.startup_failed",
                "error_code": error.code,
                "error": error.message,
                "duration_ms": duration_ms,
            },
        )

    async def _schedule_stop(
        self, record: _WorkerRecord, *, request_id: str | None, reason: str
    ) -> asyncio.Task[None]:
        model_id = record.model.id
        async with self._lock:
            existing = self._stop_tasks.get(model_id)
            if existing is not None:
                return existing
            record.state = "stopping"
            task = asyncio.create_task(
                self._stop_worker_impl(record, request_id=request_id, reason=reason)
            )
            self._stop_tasks[model_id] = task

            def _done(completed: asyncio.Task[None]) -> None:
                if self._stop_tasks.get(model_id) is completed:
                    self._stop_tasks.pop(model_id, None)
                if not completed.cancelled():
                    completed.exception()

            task.add_done_callback(_done)
            return task

    async def _stop_worker_impl(
        self, record: _WorkerRecord, *, request_id: str | None, reason: str
    ) -> None:
        model_id = record.model.id
        started_at = self._clock()
        start_task = self._start_tasks.get(model_id)
        if start_task is not None and not start_task.done():
            start_task.cancel()
            await asyncio.gather(start_task, return_exceptions=True)
        await self._drain_leases(record, request_id=request_id, reason=reason)
        await self._remove_model_containers(record, reason=reason)
        async with self._lock:
            record.state = "stopped"
            record.container_id = None
            record.address = None
            record.last_error = None
            record.health_failures = 0
            record.leases.clear()
            record.last_used_at = None
            record.started_at = None
        duration_ms = round((self._clock() - started_at) * 1000, 3)
        logger.info(
            "worker.container.stopped",
            extra={
                "event": "worker.container.stopped",
                "component": COMPONENT,
                "worker_id": record.worker_id,
                "model_id": model_id,
                "request_id": request_id,
                "reason": reason,
                "duration_ms": duration_ms,
            },
        )

    async def _drain_leases(
        self, record: _WorkerRecord, *, request_id: str | None, reason: str
    ) -> None:
        """Wait for active request leases to finish before removing a worker."""

        announced = False
        while True:
            async with self._lock:
                self._prune_expired_leases(record, self._clock())
                remaining = len(record.leases)
            if remaining == 0:
                return
            if not announced:
                announced = True
                logger.info(
                    "worker.unload.waiting",
                    extra={
                        "event": "worker.unload.waiting",
                        "component": COMPONENT,
                        "worker_id": record.worker_id,
                        "model_id": record.model.id,
                        "request_id": request_id,
                        "reason": reason,
                        "active_leases": remaining,
                    },
                )
            await self._sleep(0.01)

    def _prune_expired_leases(self, record: _WorkerRecord, now: float) -> None:
        expired = [
            lease_id
            for lease_id, expires_at in record.leases.items()
            if expires_at <= now
        ]
        for lease_id in expired:
            record.leases.pop(lease_id, None)

    # -- Docker cleanup helpers -------------------------------------------

    def _is_managed(self, container: ContainerInfo) -> bool:
        return (
            container.labels.get(LABEL_MANAGED) == "true"
            and container.labels.get(LABEL_STACK) == self._settings.docker.stack_id
        )

    async def _reap_orphans(self) -> None:
        labels = {
            LABEL_MANAGED: "true",
            LABEL_STACK: self._settings.docker.stack_id,
        }
        try:
            containers = await self._docker.list_containers(labels=labels)
        except DockerError as exc:
            self._docker_degraded = True
            logger.error(
                "supervisor orphan listing failed",
                extra={
                    "event": "supervisor.orphans_failed",
                    "component": COMPONENT,
                    "error": str(exc),
                },
            )
            return
        self._docker_degraded = False
        removed: list[str] = []
        for container in containers:
            if not self._is_managed(container):
                continue
            try:
                await self._docker.remove_container(container.id, force=True)
                removed.append(container.labels.get(LABEL_MODEL_ID, container.id))
            except DockerError as exc:
                logger.warning(
                    "supervisor orphan removal failed",
                    extra={
                        "event": "supervisor.orphan_remove_failed",
                        "component": COMPONENT,
                        "container_id": container.id,
                        "error": str(exc),
                    },
                )
        logger.info(
            "supervisor.orphans.reaped",
            extra={
                "event": "supervisor.orphans.reaped",
                "component": COMPONENT,
                "reaped_count": len(removed),
                "model_ids": ",".join(removed) if removed else None,
            },
        )

    async def _remove_model_containers(self, record: _WorkerRecord, *, reason: str) -> None:
        model_id = record.model.id
        labels = {
            LABEL_MANAGED: "true",
            LABEL_STACK: self._settings.docker.stack_id,
            LABEL_MODEL_ID: model_id,
        }
        containers: list[ContainerInfo] = []
        try:
            containers = await self._docker.list_containers(labels=labels)
        except DockerError as exc:
            logger.warning(
                "worker container listing failed during cleanup",
                extra={
                    "event": "worker.cleanup.list_failed",
                    "component": COMPONENT,
                    "worker_id": record.worker_id,
                    "model_id": model_id,
                    "error": str(exc),
                },
            )
        seen: set[str] = set()
        for container in containers:
            if not self._is_managed(container):
                continue
            if container.labels.get(LABEL_MODEL_ID) != model_id:
                continue
            seen.add(container.id)
            await self._remove_container(container.id, record, reason)
        if record.container_id is not None and record.container_id not in seen:
            await self._remove_container(record.container_id, record, reason)

    async def _remove_container(
        self, container_id: str, record: _WorkerRecord, reason: str
    ) -> None:
        try:
            await self._docker.stop_container(
                container_id, timeout=self._settings.docker.stop_timeout_seconds
            )
        except DockerError as exc:
            logger.debug(
                "worker container stop failed; removing anyway",
                extra={
                    "event": "worker.container.stop_failed",
                    "component": COMPONENT,
                    "worker_id": record.worker_id,
                    "model_id": record.model.id,
                    "container_id": container_id,
                    "reason": reason,
                    "error": str(exc),
                },
            )
        try:
            await self._docker.remove_container(container_id, force=True)
        except DockerError as exc:
            logger.warning(
                "worker container removal failed",
                extra={
                    "event": "worker.container.remove_failed",
                    "component": COMPONENT,
                    "worker_id": record.worker_id,
                    "model_id": record.model.id,
                    "container_id": container_id,
                    "reason": reason,
                    "error": str(exc),
                },
            )

    # -- status helpers ----------------------------------------------------

    def _lease(
        self, record: _WorkerRecord, ttl_seconds: float, *, started: bool
    ) -> EnsureWorkerResponse:
        if record.address is None:
            raise WorkerStartupError(
                record.model.id, f"worker for model {record.model.id!r} has no address"
            )
        now = self._clock()
        lease_id = uuid.uuid4().hex
        record.leases[lease_id] = now + ttl_seconds
        record.last_used_at = now
        return EnsureWorkerResponse(
            model_id=record.model.id,
            worker_id=record.worker_id,
            state=record.state,
            address=record.address,
            container_id=record.container_id,
            lease_id=lease_id,
            started=started,
        )

    def _status(self, record: _WorkerRecord) -> SupervisorWorkerStatus:
        return SupervisorWorkerStatus(
            model_id=record.model.id,
            worker_id=record.worker_id,
            adapter=record.model.adapter,
            runtime=record.runtime,
            state=record.state,
            address=record.address,
            container_id=record.container_id,
            gpu_ids=list(record.model.gpu_ids),
            preload=record.model.preload,
            active_leases=len(record.leases),
            last_error=record.last_error,
        )


__all__ = [
    "WorkerManager",
    "WorkerNotFoundError",
    "WorkerStartupError",
]
