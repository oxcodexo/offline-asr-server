"""Priority scheduling for synchronous requests and asynchronous chunks.

Each model gets one scheduler. Worker calls share a fixed number of slots; sync
requests are dispatched ahead of queued async chunks while preserving FIFO
order within each class. A dispatched call is never preempted.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypeVar

from asr_gateway.manifest import ModelEntry

logger = logging.getLogger("asr_gateway.scheduler")

T = TypeVar("T")
T_co = TypeVar("T_co", covariant=True)


class SyncWaitTimeout(Exception):
    """A synchronous request exceeded its model wait budget."""


class SchedulerCancelled(Exception):
    """Scheduled work was removed before it could execute."""


class SyncRequestCancelled(Exception):
    """A queued synchronous request was removed before dispatch."""


class ScheduledOperation(Protocol[T_co]):
    """A worker call split into preparation and non-preemptive execution."""

    async def prepare(self) -> None: ...

    async def execute(self) -> T_co: ...

    async def release(self) -> None: ...


_State = Literal["queued", "preparing", "executing", "done"]


@dataclass
class _Entry[T]:
    kind: Literal["sync", "async"]
    operation: ScheduledOperation[T]
    future: asyncio.Future[T]
    deadline: float | None = None
    job_id: str | None = None
    request_id: str | None = None
    state: _State = "queued"
    cancelled: bool = False
    task: asyncio.Task[None] | None = None
    timer: asyncio.TimerHandle | None = None


@dataclass
class _JobWaiter:
    job_id: str
    future: asyncio.Future[None]


@dataclass
class ModelScheduler:
    """Two-class per-model scheduler with bounded async job admission."""

    model_id: str
    worker_concurrency: int
    queue_depth: int
    _sync_waiters: deque[_Entry[Any]] = field(default_factory=deque, repr=False)
    _async_waiters: deque[_Entry[Any]] = field(default_factory=deque, repr=False)
    _in_flight: int = 0
    _in_flight_sync: int = 0
    _in_flight_async: int = 0
    _dispatch_tasks: set[asyncio.Task[None]] = field(default_factory=set, repr=False)
    _entries_by_task: dict[asyncio.Task[None], _Entry[Any]] = field(
        default_factory=dict, repr=False
    )
    _queued_jobs: set[str] = field(default_factory=set, repr=False)
    _active_jobs: set[str] = field(default_factory=set, repr=False)
    _cancelled_jobs: set[str] = field(default_factory=set, repr=False)
    _active_waiters: deque[_JobWaiter] = field(default_factory=deque, repr=False)
    _closed: bool = False
    _dispatched_total: int = 0
    _sync_timeouts_total: int = 0
    _queue_rejections_total: int = 0

    def __post_init__(self) -> None:
        if self.worker_concurrency < 1:
            raise ValueError("worker_concurrency must be at least 1")
        if self.queue_depth < 1:
            raise ValueError("queue_depth must be at least 1")

    # -- admissions and capacities -----------------------------------------

    def reserve_async_job(self, job_id: str, *, enforce_limit: bool = True) -> bool:
        """Reserve queue depth for an async job submission."""

        if job_id in self._queued_jobs or job_id in self._active_jobs:
            return True
        self._cancelled_jobs.discard(job_id)
        if enforce_limit and len(self._queued_jobs) >= self.queue_depth:
            self._queue_rejections_total += 1
            return False
        self._queued_jobs.add(job_id)
        return True

    def adopt_async_job(self, job_id: str) -> None:
        """Account for a persisted job after restart without rejecting it."""

        if job_id not in self._active_jobs:
            self._queued_jobs.add(job_id)
            self._cancelled_jobs.discard(job_id)

    def has_active_capacity(self, job_id: str) -> bool:
        """Whether an active permit could be granted without waiting."""

        if self._closed or job_id in self._cancelled_jobs:
            return False
        if job_id in self._active_jobs:
            return True
        return (
            not self._active_waiters
            and len(self._active_jobs) < self.worker_concurrency
        )

    def try_acquire_active_job(self, job_id: str) -> bool:
        """Try to grant an active execution permit without waiting."""

        if not self.has_active_capacity(job_id):
            return False
        if job_id not in self._active_jobs:
            self._activate_job(job_id)
        return True

    async def acquire_active_job(self, job_id: str) -> None:
        """Acquire an active execution permit in FIFO order."""

        if self._closed or job_id in self._cancelled_jobs:
            raise SchedulerCancelled()
        if job_id in self._active_jobs:
            return
        if not self._active_waiters and len(self._active_jobs) < self.worker_concurrency:
            self._activate_job(job_id)
            return
        waiter = _JobWaiter(job_id=job_id, future=asyncio.get_running_loop().create_future())
        self._active_waiters.append(waiter)
        try:
            await waiter.future
        except asyncio.CancelledError:
            self._remove_active_waiter(waiter)
            raise

    def release_active_job(self, job_id: str) -> None:
        if job_id not in self._active_jobs:
            return
        self._active_jobs.discard(job_id)
        self._grant_waiting_jobs()

    def release_queued_reservation(self, job_id: str) -> None:
        """Drop queue-depth accounting for a submission that never persisted."""

        self._queued_jobs.discard(job_id)

    def release_job(self, job_id: str) -> None:
        """Release all capacity held by a terminal async job."""

        self._queued_jobs.discard(job_id)
        self._discard_active_waiters(job_id)
        self.release_active_job(job_id)
        self._cancelled_jobs.discard(job_id)

    def cancel_job(self, job_id: str) -> None:
        """Remove queued/preparing work; never interrupt an executing call."""

        self._cancelled_jobs.add(job_id)
        self._discard_active_waiters(job_id)
        for entry in list(self._async_waiters):
            if entry.job_id != job_id or entry.state != "queued":
                continue
            self._remove_waiter(entry)
            entry.state = "done"
            if not entry.future.done():
                entry.future.set_exception(SchedulerCancelled())
        for task, entry in list(self._entries_by_task.items()):
            if entry.kind != "async" or entry.job_id != job_id:
                continue
            if entry.state == "preparing" and not entry.cancelled:
                entry.cancelled = True
                task.cancel()

    def _discard_active_waiters(self, job_id: str) -> None:
        for waiter in list(self._active_waiters):
            if waiter.job_id != job_id:
                continue
            self._remove_active_waiter(waiter)
            if not waiter.future.done():
                waiter.future.set_exception(SchedulerCancelled())

    def _remove_active_waiter(self, waiter: _JobWaiter) -> None:
        with contextlib.suppress(ValueError):
            self._active_waiters.remove(waiter)

    def _activate_job(self, job_id: str) -> None:
        self._queued_jobs.discard(job_id)
        self._active_jobs.add(job_id)

    def _grant_waiting_jobs(self) -> None:
        while self._active_waiters and len(self._active_jobs) < self.worker_concurrency:
            waiter = self._active_waiters.popleft()
            if waiter.future.done():
                continue
            self._activate_job(waiter.job_id)
            waiter.future.set_result(None)

    # -- scheduled calls ----------------------------------------------------

    async def run_sync(
        self,
        operation: ScheduledOperation[T],
        *,
        timeout: float,
        request_id: str | None = None,
    ) -> T:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        if deadline <= loop.time():
            raise SyncWaitTimeout()
        entry: _Entry[T] = _Entry(
            kind="sync",
            operation=operation,
            future=loop.create_future(),
            deadline=deadline,
            request_id=request_id,
        )
        entry.timer = loop.call_at(deadline, self._expire_sync_entry, entry)
        self._sync_waiters.append(entry)
        self._drain()
        try:
            return await entry.future
        except asyncio.CancelledError:
            await self._abort_entry(entry)
            raise

    def cancel_sync(self, request_id: str) -> str:
        """Remove a queued sync request; executing calls are never preempted."""

        for entry in list(self._sync_waiters):
            if entry.request_id != request_id or entry.state != "queued":
                continue
            self._remove_waiter(entry)
            if entry.timer is not None:
                entry.timer.cancel()
                entry.timer = None
            entry.state = "done"
            if not entry.future.done():
                entry.future.set_exception(SyncRequestCancelled())
            return "queued_cancelled"
        for entry in self._entries_by_task.values():
            if (
                entry.kind == "sync"
                and entry.request_id == request_id
                and entry.state in {"preparing", "executing"}
            ):
                return "work_may_continue"
        return "unchanged"

    async def run_async_chunk(self, job_id: str, operation: ScheduledOperation[T]) -> T:
        if job_id in self._cancelled_jobs:
            raise SchedulerCancelled()
        loop = asyncio.get_running_loop()
        entry: _Entry[T] = _Entry(
            kind="async",
            operation=operation,
            future=loop.create_future(),
            job_id=job_id,
        )
        self._async_waiters.append(entry)
        self._drain()
        try:
            return await entry.future
        except asyncio.CancelledError:
            await self._abort_entry(entry)
            raise

    def _drain(self) -> None:
        if self._closed:
            return
        while self._in_flight < self.worker_concurrency:
            entry = self._next_waiter()
            if entry is None:
                return
            entry.state = "preparing"
            if entry.timer is not None:
                entry.timer.cancel()
                entry.timer = None
            self._in_flight += 1
            if entry.kind == "sync":
                self._in_flight_sync += 1
            else:
                self._in_flight_async += 1
            self._dispatched_total += 1
            task = asyncio.create_task(
                self._run_entry(entry), name=f"asr-scheduler-{self.model_id}"
            )
            entry.task = task
            self._dispatch_tasks.add(task)
            self._entries_by_task[task] = entry
            task.add_done_callback(
                functools.partial(self._dispatch_finished, entry)
            )

    def _next_waiter(self) -> _Entry[Any] | None:
        while self._sync_waiters:
            entry = self._sync_waiters.popleft()
            if entry.state == "queued":
                return entry
        while self._async_waiters:
            entry = self._async_waiters.popleft()
            if entry.state == "queued" and not entry.cancelled:
                return entry
        return None

    async def _run_entry(self, entry: _Entry[Any]) -> None:
        operation = entry.operation
        try:
            if entry.kind == "sync":
                assert entry.deadline is not None
                try:
                    async with asyncio.timeout_at(entry.deadline):
                        await operation.prepare()
                except TimeoutError:
                    self._sync_timeouts_total += 1
                    raise SyncWaitTimeout() from None
                if asyncio.get_running_loop().time() >= entry.deadline:
                    self._sync_timeouts_total += 1
                    raise SyncWaitTimeout()
            else:
                if entry.cancelled:
                    raise SchedulerCancelled()
                await operation.prepare()
                if entry.cancelled:
                    raise SchedulerCancelled()
            entry.state = "executing"
            result = await operation.execute()
            if not entry.future.done():
                entry.future.set_result(result)
        except asyncio.CancelledError:
            if entry.cancelled and not entry.future.done():
                entry.future.set_exception(SchedulerCancelled())
            elif not entry.future.done():
                entry.future.cancel()
        except BaseException as exc:
            if not entry.future.done():
                entry.future.set_exception(exc)
        finally:
            try:
                await operation.release()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "scheduler.release_failed",
                    extra={
                        "event": "scheduler.release_failed",
                        "model_id": self.model_id,
                    },
                )
            finally:
                current_task = asyncio.current_task()
                if current_task is not None:
                    self._finish_entry(entry, current_task)

    def _dispatch_finished(
        self, entry: _Entry[Any], task: asyncio.Task[None]
    ) -> None:
        """Release scheduling state even if cancellation beat task startup."""

        if not entry.future.done():
            if entry.cancelled:
                entry.future.set_exception(SchedulerCancelled())
            else:
                entry.future.cancel()
        self._finish_entry(entry, task)

    def _finish_entry(self, entry: _Entry[Any], task: asyncio.Task[None]) -> None:
        if entry.state == "done":
            return
        entry.state = "done"
        if entry.timer is not None:
            entry.timer.cancel()
            entry.timer = None
        self._in_flight -= 1
        if entry.kind == "sync":
            self._in_flight_sync -= 1
        else:
            self._in_flight_async -= 1
        self._dispatch_tasks.discard(task)
        self._entries_by_task.pop(task, None)
        self._compact_done_waiters()
        self._drain()

    def _expire_sync_entry(self, entry: _Entry[Any]) -> None:
        entry.timer = None
        if entry.state != "queued":
            return
        self._remove_waiter(entry)
        entry.state = "done"
        self._sync_timeouts_total += 1
        if not entry.future.done():
            entry.future.set_exception(SyncWaitTimeout())

    def _remove_waiter(self, entry: _Entry[Any]) -> None:
        queue = self._sync_waiters if entry.kind == "sync" else self._async_waiters
        with contextlib.suppress(ValueError):
            queue.remove(entry)

    def _compact_done_waiters(self) -> None:
        # Queued removals already mutate the deque; this also drops any stale
        # entries left behind by cancellation or shutdown.
        self._sync_waiters = deque(
            entry for entry in self._sync_waiters if entry.state == "queued"
        )
        self._async_waiters = deque(
            entry for entry in self._async_waiters if entry.state == "queued"
        )

    async def _abort_entry(self, entry: _Entry[Any]) -> None:
        if entry.timer is not None:
            entry.timer.cancel()
            entry.timer = None
        if entry.state == "queued":
            self._remove_waiter(entry)
            entry.state = "done"
            if not entry.future.done():
                entry.future.cancel()
            return
        task = entry.task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if entry.future.done():
            if not entry.future.cancelled():
                entry.future.exception()
        else:
            entry.future.cancel()

    async def close(self) -> None:
        self._closed = True
        for entry in [*self._sync_waiters, *self._async_waiters]:
            if entry.timer is not None:
                entry.timer.cancel()
                entry.timer = None
            entry.state = "done"
            if not entry.future.done():
                entry.future.set_exception(SchedulerCancelled())
        self._sync_waiters.clear()
        self._async_waiters.clear()
        for waiter in self._active_waiters:
            if not waiter.future.done():
                waiter.future.set_exception(SchedulerCancelled())
        self._active_waiters.clear()
        tasks = list(self._dispatch_tasks)
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._dispatch_tasks.clear()
        self._entries_by_task.clear()
        self._queued_jobs.clear()
        self._active_jobs.clear()
        self._cancelled_jobs.clear()

    # -- introspection ------------------------------------------------------

    def snapshot(self) -> dict[str, int]:
        return {
            "worker_concurrency": self.worker_concurrency,
            "max_queued_jobs": self.queue_depth,
            "queued_sync": sum(
                1 for entry in self._sync_waiters if entry.state == "queued"
            ),
            "queued_async_chunks": sum(
                1
                for entry in self._async_waiters
                if entry.state == "queued" and not entry.cancelled
            ),
            "queued_async_jobs": len(self._queued_jobs),
            "active_async_jobs": len(self._active_jobs),
            "in_flight": self._in_flight,
            "in_flight_sync": self._in_flight_sync,
            "in_flight_async": self._in_flight_async,
            "dispatched_total": self._dispatched_total,
            "sync_timeouts_total": self._sync_timeouts_total,
            "queue_rejections_total": self._queue_rejections_total,
        }


class SchedulerRegistry:
    """Owns one scheduler per enabled model."""

    def __init__(self, models: Iterable[ModelEntry], *, max_queued_jobs_per_model: int) -> None:
        self._max_queued_jobs_per_model = max_queued_jobs_per_model
        self._schedulers = {
            model.id: ModelScheduler(
                model_id=model.id,
                worker_concurrency=model.worker_concurrency,
                queue_depth=max_queued_jobs_per_model,
            )
            for model in models
            if model.enabled
        }

    def for_model(self, model_id: str) -> ModelScheduler:
        try:
            return self._schedulers[model_id]
        except KeyError:
            raise KeyError(f"no scheduler configured for model {model_id!r}") from None

    def get(self, model_id: str) -> ModelScheduler | None:
        return self._schedulers.get(model_id)

    def reconcile(self, models: Iterable[ModelEntry]) -> None:
        """Add or update schedulers for enabled models, keeping existing ones."""

        for model in models:
            existing = self._schedulers.get(model.id)
            if existing is not None:
                existing.worker_concurrency = model.worker_concurrency
                continue
            if not model.enabled:
                continue
            self._schedulers[model.id] = ModelScheduler(
                model_id=model.id,
                worker_concurrency=model.worker_concurrency,
                queue_depth=self._queue_depth,
            )

    @property
    def _queue_depth(self) -> int:
        return self._max_queued_jobs_per_model

    def is_idle(self, model_id: str) -> bool:
        scheduler = self._schedulers.get(model_id)
        if scheduler is None:
            return True
        snapshot = scheduler.snapshot()
        return (
            snapshot["queued_sync"] == 0
            and snapshot["queued_async_chunks"] == 0
            and snapshot["queued_async_jobs"] == 0
            and snapshot["active_async_jobs"] == 0
            and snapshot["in_flight"] == 0
        )

    def ids(self) -> list[str]:
        return list(self._schedulers)

    async def retire(self, model_id: str) -> None:
        scheduler = self._schedulers.pop(model_id, None)
        if scheduler is not None:
            await scheduler.close()

    def snapshot(self) -> dict[str, dict[str, int]]:
        return {
            model_id: scheduler.snapshot()
            for model_id, scheduler in self._schedulers.items()
        }

    async def close(self) -> None:
        await asyncio.gather(
            *(scheduler.close() for scheduler in self._schedulers.values())
        )


__all__ = [
    "ModelScheduler",
    "ScheduledOperation",
    "SchedulerCancelled",
    "SchedulerRegistry",
    "SyncRequestCancelled",
    "SyncWaitTimeout",
]
