"""Scheduler priority, timeout, cancellation, and capacity tests."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from asr_gateway.manifest import ModelEntry
from asr_gateway.scheduler import (
    ModelScheduler,
    SchedulerCancelled,
    SchedulerRegistry,
    SyncWaitTimeout,
)


class FakeOperation:
    def __init__(
        self,
        name: str,
        *,
        order: list[str],
        started: asyncio.Event | None = None,
        gate: asyncio.Event | None = None,
        prepare_started: asyncio.Event | None = None,
        prepare_gate: asyncio.Event | None = None,
        result: Any = None,
    ) -> None:
        self.name = name
        self.order = order
        self.started = started
        self.gate = gate
        self.prepare_started = prepare_started
        self.prepare_gate = prepare_gate
        self.result = name if result is None else result
        self.prepared = 0
        self.executed = 0
        self.released = 0

    async def prepare(self) -> None:
        self.prepared += 1
        if self.prepare_started is not None:
            self.prepare_started.set()
        if self.prepare_gate is not None:
            await self.prepare_gate.wait()

    async def execute(self) -> Any:
        self.executed += 1
        self.order.append(self.name)
        if self.started is not None:
            self.started.set()
        if self.gate is not None:
            await self.gate.wait()
        return self.result

    async def release(self) -> None:
        self.released += 1


async def wait_for(predicate: Any, *, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        if asyncio.get_running_loop().time() >= deadline:
            raise AssertionError("condition did not become true before timeout")
        await asyncio.sleep(0.001)


def test_sync_overtakes_queued_async_with_fifo_and_no_preemption() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=1, queue_depth=5)
        order: list[str] = []
        running_started = asyncio.Event()
        running_release = asyncio.Event()
        ops = {
            "async-running": FakeOperation(
                "async-running",
                order=order,
                started=running_started,
                gate=running_release,
            ),
            "async-a": FakeOperation("async-a", order=order),
            "async-b": FakeOperation("async-b", order=order),
            "sync-1": FakeOperation("sync-1", order=order),
            "sync-2": FakeOperation("sync-2", order=order),
        }
        running = asyncio.create_task(
            scheduler.run_async_chunk("job-running", ops["async-running"])
        )
        await running_started.wait()
        task_a = asyncio.create_task(
            scheduler.run_async_chunk("job-a", ops["async-a"])
        )
        task_b = asyncio.create_task(
            scheduler.run_async_chunk("job-b", ops["async-b"])
        )
        await wait_for(
            lambda: scheduler.snapshot()["queued_async_chunks"] == 2
        )
        task_s1 = asyncio.create_task(
            scheduler.run_sync(ops["sync-1"], timeout=2.0)
        )
        task_s2 = asyncio.create_task(
            scheduler.run_sync(ops["sync-2"], timeout=2.0)
        )
        await wait_for(lambda: scheduler.snapshot()["queued_sync"] == 2)

        assert order == ["async-running"]
        assert scheduler.snapshot()["in_flight"] == 1

        running_release.set()
        results = await asyncio.gather(task_a, task_b, task_s1, task_s2)
        await running

        assert list(results) == ["async-a", "async-b", "sync-1", "sync-2"]
        assert order == ["async-running", "sync-1", "sync-2", "async-a", "async-b"]
        assert all(op.released == 1 for op in ops.values())
        assert scheduler.snapshot()["in_flight"] == 0

    asyncio.run(scenario())


def test_worker_concurrency_caps_in_flight_calls_across_classes() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=2, queue_depth=5)
        order: list[str] = []
        started: dict[str, asyncio.Event] = {
            name: asyncio.Event() for name in ["sync-1", "async-1", "sync-2", "async-2"]
        }
        gates: dict[str, asyncio.Event] = {name: asyncio.Event() for name in started}
        ops = {
            name: FakeOperation(name, order=order, started=started[name], gate=gates[name])
            for name in started
        }

        tasks = [
            asyncio.create_task(scheduler.run_async_chunk("job-1", ops["async-1"])),
            asyncio.create_task(scheduler.run_sync(ops["sync-1"], timeout=2.0)),
            asyncio.create_task(scheduler.run_async_chunk("job-2", ops["async-2"])),
            asyncio.create_task(scheduler.run_sync(ops["sync-2"], timeout=2.0)),
        ]
        await wait_for(lambda: len(order) == 2)
        assert set(order) == {"async-1", "sync-1"}
        assert scheduler.snapshot()["in_flight"] == 2

        # Free one slot: remaining sync requests dispatch ahead of async-2.
        gates[order[0]].set()
        await wait_for(lambda: len(order) == 3)
        assert scheduler.snapshot()["in_flight"] == 2
        assert order[2] == "sync-2"
        assert len(order) == 3

        for gate in gates.values():
            gate.set()
        await asyncio.gather(*tasks)
        assert len(order) == 4
        assert order[3] == "async-2"
        assert scheduler.snapshot()["in_flight"] == 0

    asyncio.run(scenario())


def test_sync_timeout_removes_queued_request_before_dispatch() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=1, queue_depth=5)
        order: list[str] = []
        running_started = asyncio.Event()
        running_release = asyncio.Event()
        running_op = FakeOperation(
            "running",
            order=order,
            started=running_started,
            gate=running_release,
        )
        running = asyncio.create_task(
            scheduler.run_async_chunk("job-running", running_op)
        )
        await running_started.wait()
        timed_out_op = FakeOperation("sync-timeout", order=order)

        with pytest.raises(SyncWaitTimeout):
            await scheduler.run_sync(timed_out_op, timeout=0.05)

        assert scheduler.snapshot()["queued_sync"] == 0
        assert timed_out_op.prepared == 0
        assert timed_out_op.executed == 0
        assert scheduler.snapshot()["sync_timeouts_total"] == 1

        running_release.set()
        await running
        await asyncio.sleep(0.01)
        assert order == ["running"]
        assert timed_out_op.executed == 0
        assert scheduler.snapshot()["in_flight"] == 0

    asyncio.run(scenario())


def test_sync_timeout_during_preparation_cancels_cold_start_without_execute() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=1, queue_depth=5)
        order: list[str] = []
        prepare_started = asyncio.Event()
        prepare_gate = asyncio.Event()
        op = FakeOperation(
            "cold-sync",
            order=order,
            prepare_started=prepare_started,
            prepare_gate=prepare_gate,
        )

        with pytest.raises(SyncWaitTimeout):
            await scheduler.run_sync(op, timeout=0.05)

        assert prepare_started.is_set()
        assert op.prepared == 1
        assert op.executed == 0
        assert op.released == 1
        assert order == []
        assert scheduler.snapshot()["in_flight"] == 0
        assert scheduler.snapshot()["sync_timeouts_total"] == 1

        follow_up = FakeOperation("follow-up", order=order)
        result = await scheduler.run_sync(follow_up, timeout=1.0)
        assert result == "follow-up"
        assert order == ["follow-up"]

    asyncio.run(scenario())


def test_queue_capacity_releases_on_dispatch_and_terminal_states() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=1, queue_depth=1)
        assert scheduler.reserve_async_job("job-a") is True
        assert scheduler.reserve_async_job("job-b") is False
        assert scheduler.snapshot()["queued_async_jobs"] == 1
        assert scheduler.snapshot()["queue_rejections_total"] == 1

        await scheduler.acquire_active_job("job-a")
        assert scheduler.snapshot()["queued_async_jobs"] == 0
        assert scheduler.snapshot()["active_async_jobs"] == 1
        assert scheduler.reserve_async_job("job-b") is True
        assert scheduler.reserve_async_job("job-c") is False

        scheduler.release_job("job-a")
        assert scheduler.snapshot()["active_async_jobs"] == 0
        scheduler.release_job("job-b")
        assert scheduler.snapshot()["queued_async_jobs"] == 0
        assert scheduler.reserve_async_job("job-c") is True

        # Persisted jobs adopted after restart may exceed the current limit,
        # but new submissions are rejected until enough capacity drains.
        scheduler.adopt_async_job("job-d")
        assert scheduler.snapshot()["queued_async_jobs"] == 2
        assert scheduler.reserve_async_job("job-e") is False
        scheduler.release_job("job-c")
        assert scheduler.reserve_async_job("job-e") is False
        scheduler.release_job("job-d")
        assert scheduler.reserve_async_job("job-e") is True

    asyncio.run(scenario())


def test_active_job_permits_are_fifo_cancellable_and_release_capacity() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=1, queue_depth=5)
        for job_id in ("job-a", "job-b", "job-c"):
            assert scheduler.reserve_async_job(job_id) is True
        await scheduler.acquire_active_job("job-a")
        order: list[str] = []

        async def acquire(job_id: str) -> None:
            await scheduler.acquire_active_job(job_id)
            order.append(job_id)

        task_b = asyncio.create_task(acquire("job-b"))
        task_c = asyncio.create_task(acquire("job-c"))
        await asyncio.sleep(0)

        scheduler.cancel_job("job-c")
        with pytest.raises(SchedulerCancelled):
            await task_c
        scheduler.release_job("job-c")
        assert scheduler.snapshot()["queued_async_jobs"] == 1

        scheduler.release_active_job("job-a")
        await task_b
        assert order == ["job-b"]
        assert scheduler.snapshot()["active_async_jobs"] == 1
        assert scheduler.snapshot()["queued_async_jobs"] == 0

        scheduler.release_job("job-b")
        assert scheduler.snapshot()["active_async_jobs"] == 0
        assert scheduler.snapshot()["queued_async_jobs"] == 0

    asyncio.run(scenario())


def test_cancel_removes_queued_chunk_but_never_interrupts_running_chunk() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=1, queue_depth=5)
        order: list[str] = []
        running_started = asyncio.Event()
        running_release = asyncio.Event()
        running_op = FakeOperation(
            "running",
            order=order,
            started=running_started,
            gate=running_release,
        )
        queued_op = FakeOperation("queued", order=order)
        running_task = asyncio.create_task(
            scheduler.run_async_chunk("job-running", running_op)
        )
        await running_started.wait()
        queued_task = asyncio.create_task(
            scheduler.run_async_chunk("job-queued", queued_op)
        )
        await wait_for(
            lambda: scheduler.snapshot()["queued_async_chunks"] == 1
        )

        scheduler.cancel_job("job-queued")
        with pytest.raises(SchedulerCancelled):
            await queued_task
        assert queued_op.prepared == 0
        assert queued_op.executed == 0
        assert scheduler.snapshot()["queued_async_chunks"] == 0

        scheduler.cancel_job("job-running")
        await asyncio.sleep(0.01)
        assert not running_task.done()
        running_release.set()
        assert await running_task == "running"
        assert order == ["running"]
        assert scheduler.snapshot()["in_flight"] == 0

    asyncio.run(scenario())


def test_cancel_during_preparation_stops_dispatch_and_releases_slot() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=1, queue_depth=5)
        order: list[str] = []
        prepare_started = asyncio.Event()
        prepare_gate = asyncio.Event()
        op = FakeOperation(
            "job-preparing",
            order=order,
            prepare_started=prepare_started,
            prepare_gate=prepare_gate,
        )
        task = asyncio.create_task(
            scheduler.run_async_chunk("job-preparing", op)
        )
        await prepare_started.wait()
        assert scheduler.snapshot()["in_flight"] == 1

        scheduler.cancel_job("job-preparing")
        with pytest.raises(SchedulerCancelled):
            await task

        assert op.prepared == 1
        assert op.executed == 0
        assert op.released == 1
        assert order == []
        snapshot = scheduler.snapshot()
        assert snapshot["in_flight"] == 0
        assert snapshot["queued_async_chunks"] == 0
        assert snapshot["dispatched_total"] == 1

        follow_up = FakeOperation("job-next", order=order)
        assert await scheduler.run_async_chunk("job-next", follow_up) == "job-next"
        assert order == ["job-next"]
        assert scheduler.snapshot()["in_flight"] == 0

    asyncio.run(scenario())


def test_cancel_after_dispatch_before_task_start_releases_slot() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=1, queue_depth=5)
        order: list[str] = []
        op = FakeOperation("job-cancelled", order=order)
        task = asyncio.create_task(
            scheduler.run_async_chunk("job-cancelled", op)
        )
        # Let run_async_chunk queue and create the dispatch task, then run
        # before that dispatch task's first coroutine step.
        await asyncio.sleep(0)
        assert scheduler.snapshot()["in_flight"] == 1
        assert op.prepared == 0

        scheduler.cancel_job("job-cancelled")
        with pytest.raises(SchedulerCancelled):
            await task

        assert op.prepared == 0
        assert op.executed == 0
        assert order == []
        snapshot = scheduler.snapshot()
        assert snapshot["in_flight"] == 0
        assert snapshot["queued_async_chunks"] == 0

        follow_up = FakeOperation("job-next", order=order)
        assert await scheduler.run_async_chunk("job-next", follow_up) == "job-next"

    asyncio.run(scenario())


def test_sync_execution_past_deadline_is_not_preempted() -> None:
    async def scenario() -> None:
        scheduler = ModelScheduler("m", worker_concurrency=1, queue_depth=5)
        order: list[str] = []
        started = asyncio.Event()
        gate = asyncio.Event()
        op = FakeOperation(
            "sync-slow", order=order, started=started, gate=gate
        )
        task = asyncio.create_task(scheduler.run_sync(op, timeout=0.05))
        await started.wait()
        await asyncio.sleep(0.1)
        assert not task.done()

        gate.set()
        assert await task == "sync-slow"
        assert order == ["sync-slow"]
        assert op.executed == 1
        assert op.released == 1
        snapshot = scheduler.snapshot()
        assert snapshot["in_flight"] == 0
        assert snapshot["sync_timeouts_total"] == 0

    asyncio.run(scenario())


def test_registry_isolates_queue_depth_and_concurrency_per_model() -> None:
    async def scenario() -> None:
        models = [
            ModelEntry(
                id="model-a",
                enabled=True,
                adapter="fake",
                worker_concurrency=1,
            ),
            ModelEntry(
                id="model-b",
                enabled=True,
                adapter="fake",
                worker_concurrency=2,
            ),
            ModelEntry(
                id="model-disabled",
                enabled=False,
                adapter="fake",
            ),
        ]
        registry = SchedulerRegistry(models, max_queued_jobs_per_model=1)
        assert set(registry.snapshot()) == {"model-a", "model-b"}
        model_a = registry.for_model("model-a")
        model_b = registry.for_model("model-b")
        assert model_a.worker_concurrency == 1
        assert model_b.worker_concurrency == 2

        assert model_a.reserve_async_job("a-1") is True
        assert model_a.reserve_async_job("a-2") is False
        assert model_b.reserve_async_job("b-1") is True
        assert model_b.reserve_async_job("b-2") is False
        assert model_a.snapshot()["queue_rejections_total"] == 1
        assert model_b.snapshot()["queue_rejections_total"] == 1
        assert registry.get("model-disabled") is None

        order: list[str] = []
        started_a = asyncio.Event()
        gate_a = asyncio.Event()
        op_a = FakeOperation(
            "a", order=order, started=started_a, gate=gate_a
        )
        op_b = FakeOperation("b", order=order)
        task_a = asyncio.create_task(model_a.run_sync(op_a, timeout=2.0))
        await started_a.wait()
        assert await model_b.run_async_chunk("b-1", op_b) == "b"
        assert order == ["a", "b"]
        assert model_a.snapshot()["in_flight"] == 1
        assert model_b.snapshot()["in_flight"] == 0

        gate_a.set()
        await task_a
        assert order == ["a", "b"]

    asyncio.run(scenario())
