from __future__ import annotations

import asyncio
import time
from collections.abc import Coroutine
from pathlib import Path
from typing import Any

import pytest

from asr_supervisor.docker import DockerError
from asr_supervisor.health import HttpWorkerHealthProbe
from asr_supervisor.manager import WorkerManager, WorkerStartupError
from tests.supervisor_support import (
    FakeDockerClient,
    StaticAddressResolver,
    async_wait_until,
    fake_model_spec,
    orphan_container,
    write_supervisor_files,
)
from tests.support import control_fake_worker


def run[T](coro: Coroutine[Any, Any, T]) -> T:
    return asyncio.run(coro)


class ManualClock:
    def __init__(self, value: float = 100.0) -> None:
        self.value = value

    def __call__(self) -> float:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value += seconds


def make_manager(
    files: Any,
    docker: FakeDockerClient,
    worker_url: str,
    *,
    clock: ManualClock | None = None,
) -> WorkerManager:
    config = files.load()
    if clock is None:
        return WorkerManager(
            config,
            docker=docker,
            health=HttpWorkerHealthProbe(),
            address_resolver=StaticAddressResolver(worker_url),
        )
    return WorkerManager(
        config,
        docker=docker,
        health=HttpWorkerHealthProbe(),
        address_resolver=StaticAddressResolver(worker_url),
        clock=clock,
    )


def test_preload_starts_at_boot_lazy_starts_on_request_and_idle_unloads(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        models = [
            fake_model_spec(
                tmp_path,
                "preload-model",
                preload=True,
                idle_ttl_seconds=1,
                gpu_ids=[0],
                gpu_memory_utilization=0.2,
            ),
            fake_model_spec(
                tmp_path,
                "lazy-model",
                preload=False,
                idle_ttl_seconds=1,
                gpu_ids=[1],
                gpu_memory_utilization=0.2,
            ),
        ]
        files = write_supervisor_files(
            tmp_path,
            models=models,
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        clock = ManualClock()
        manager = make_manager(files, docker, worker_url, clock=clock)
        try:
            await manager.start()
            await async_wait_until(
                lambda: manager.status("preload-model").state == "running",
                message="preload model did not become running",
            )

            assert manager.status("lazy-model").state == "stopped"
            assert len(docker.specs_for_model("preload-model")) == 1
            assert docker.specs_for_model("lazy-model") == []

            first = await manager.ensure_worker("lazy-model", request_id="req-lazy-1")
            assert first.state == "running"
            assert first.address == worker_url
            assert first.started is True
            assert first.lease_id
            assert len(docker.specs_for_model("lazy-model")) == 1
            assert manager.status("lazy-model").active_leases == 1

            second = await manager.ensure_worker("lazy-model", request_id="req-lazy-2")
            assert second.address == worker_url
            assert second.container_id == first.container_id
            assert second.started is False
            assert second.lease_id != first.lease_id
            assert len(docker.specs_for_model("lazy-model")) == 1
            assert manager.status("lazy-model").active_leases == 2

            clock.advance(10)
            await manager.maintenance_tick(run_health=False, run_idle=True)
            assert manager.status("lazy-model").state == "running"

            await manager.release_worker("lazy-model", first.lease_id)
            assert manager.status("lazy-model").active_leases == 1
            await manager.release_worker("lazy-model", second.lease_id)
            assert manager.status("lazy-model").active_leases == 0

            clock.advance(1)
            await manager.maintenance_tick(run_health=False, run_idle=True)

            assert manager.status("lazy-model").state == "stopped"
            assert docker.containers_for_model("lazy-model") == []
            assert manager.status("preload-model").state == "running"
            assert len(docker.containers_for_model("preload-model")) == 1
        finally:
            await manager.stop()

    run(scenario())


def test_concurrent_cold_starts_share_one_container(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "cold-model")],
            startup_timeout_seconds=2.0,
            health_poll_interval_seconds=0.01,
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        manager = make_manager(files, docker, worker_url)
        control_fake_worker(worker_url, health_fail_count=4)
        try:
            await manager.start()
            results = await asyncio.gather(
                *(
                    manager.ensure_worker("cold-model", request_id=f"req-cold-{index}")
                    for index in range(6)
                )
            )

            assert len(docker.specs_for_model("cold-model")) == 1
            assert {result.container_id for result in results} == {
                results[0].container_id
            }
            assert {result.address for result in results} == {worker_url}
            assert all(result.state == "running" for result in results)
            assert len({result.lease_id for result in results}) == 6
            assert manager.status("cold-model").active_leases == 6
            assert sum(result.started for result in results) == 1

            for result in results:
                await manager.release_worker("cold-model", result.lease_id)
            assert manager.status("cold-model").active_leases == 0
        finally:
            control_fake_worker(worker_url, health_failing=False, health_fail_count=0)
            await manager.stop()

    run(scenario())


def test_startup_timeout_fails_clearly_removes_container_and_can_recover(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "slow-model")],
            startup_timeout_seconds=0.08,
            health_poll_interval_seconds=0.01,
            request_timeout_seconds=0.05,
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        manager = make_manager(files, docker, worker_url)
        control_fake_worker(worker_url, health_failing=True)
        try:
            await manager.start()
            with pytest.raises(WorkerStartupError) as error:
                await manager.ensure_worker("slow-model", request_id="req-timeout")

            assert error.value.code == "worker_startup_timeout"
            assert "slow-model" in str(error.value)
            assert "did not become healthy" in str(error.value)
            assert docker.containers_for_model("slow-model") == []
            assert docker.removed_ids
            status = manager.status("slow-model")
            assert status.state == "unhealthy"
            assert status.address is None
            assert status.last_error is not None
            assert "did not become healthy" in status.last_error
            readiness = manager.readiness()
            assert readiness.status == "degraded"
            assert readiness.unhealthy_models == ["slow-model"]

            control_fake_worker(worker_url, health_failing=False, health_fail_count=0)
            recovered = await manager.ensure_worker("slow-model", request_id="req-recover")
            assert recovered.state == "running"
            assert len(docker.specs_for_model("slow-model")) == 2
            assert manager.readiness().status == "ok"
            assert manager.readiness().unhealthy_models == []
        finally:
            control_fake_worker(worker_url, health_failing=False, health_fail_count=0)
            await manager.stop()

    run(scenario())


def test_crashed_worker_is_detected_removed_and_recreated(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "crash-model")],
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        manager = make_manager(files, docker, worker_url)
        try:
            await manager.start()
            route = await manager.ensure_worker("crash-model", request_id="req-crash")
            old_container_id = route.container_id
            assert old_container_id is not None

            docker.simulate_crash("crash-model")
            await manager.maintenance_tick(run_health=True, run_idle=False)
            await async_wait_until(
                lambda: (
                    manager.status("crash-model").state == "running"
                    and manager.status("crash-model").container_id != old_container_id
                ),
                message="crashed worker was not recreated",
            )

            assert old_container_id in docker.removed_ids
            assert len(docker.specs_for_model("crash-model")) == 2
            assert manager.status("crash-model").active_leases == 1
            await manager.release_worker("crash-model", route.lease_id)
        finally:
            await manager.stop()

    run(scenario())


def test_unhealthy_worker_is_detected_removed_and_recreated(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "unhealthy-model")],
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
            health_failures_before_recreate=2,
        )
        docker = FakeDockerClient()
        manager = make_manager(files, docker, worker_url)
        try:
            await manager.start()
            route = await manager.ensure_worker("unhealthy-model")
            old_container_id = route.container_id
            assert old_container_id is not None

            control_fake_worker(worker_url, health_fail_count=2)
            await manager.maintenance_tick(run_health=True, run_idle=False)
            assert manager.status("unhealthy-model").state == "running"
            await manager.maintenance_tick(run_health=True, run_idle=False)
            await async_wait_until(
                lambda: (
                    manager.status("unhealthy-model").state == "running"
                    and manager.status("unhealthy-model").container_id != old_container_id
                ),
                message="unhealthy worker was not recreated",
            )

            assert old_container_id in docker.removed_ids
            assert len(docker.specs_for_model("unhealthy-model")) == 2
            await manager.release_worker("unhealthy-model", route.lease_id)
        finally:
            control_fake_worker(worker_url, health_failing=False, health_fail_count=0)
            await manager.stop()

    run(scenario())


def test_orphan_cleanup_removes_only_managed_containers_for_this_stack(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "fake-echo")],
            stack_id="test-stack",
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        docker.add_existing(orphan_container("orphan-managed", model_id="fake-echo"))
        docker.add_existing(
            orphan_container(
                "unlabeled-container",
                model_id="fake-echo",
                managed=False,
                name="postgres",
            )
        )
        docker.add_existing(
            orphan_container(
                "other-stack-container",
                model_id="fake-echo",
                stack_id="other-stack",
            )
        )
        manager = make_manager(files, docker, "http://127.0.0.1:1")
        try:
            await manager.start()

            assert "orphan-managed" in docker.removed_ids
            assert "unlabeled-container" in docker.containers
            assert docker.containers["unlabeled-container"].labels == {}
            assert "other-stack-container" in docker.containers
        finally:
            await manager.stop()

    run(scenario())


def test_runtime_image_allowlist_guard_prevents_worker_creation(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "fake-echo")],
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        config = files.load()
        config.settings.docker.images.pop("fake")
        docker = FakeDockerClient()
        manager = WorkerManager(
            config,
            docker=docker,
            health=HttpWorkerHealthProbe(),
            address_resolver=StaticAddressResolver(worker_url),
        )
        try:
            await manager.start()
            with pytest.raises(WorkerStartupError) as error:
                await manager.ensure_worker("fake-echo")

            assert error.value.code == "image_not_allowed"
            assert docker.specs == []
            assert docker.containers == {}
        finally:
            await manager.stop()

    run(scenario())


def test_expired_lease_does_not_keep_worker_alive(tmp_path: Path, worker_url: str) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "lazy-model", idle_ttl_seconds=1)],
            lease_ttl_seconds=5.0,
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        clock = ManualClock()
        manager = make_manager(files, docker, worker_url, clock=clock)
        try:
            await manager.start()
            await manager.ensure_worker("lazy-model")
            clock.advance(300.0)
            await manager.maintenance_tick(run_health=False, run_idle=True)

            assert manager.status("lazy-model").state == "stopped"
            assert docker.containers_for_model("lazy-model") == []
        finally:
            await manager.stop()

    run(scenario())


def test_unhealthy_preload_is_recreated_by_maintenance(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "preload-model", preload=True)],
            startup_timeout_seconds=0.05,
            health_poll_interval_seconds=0.01,
            request_timeout_seconds=0.05,
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        manager = make_manager(files, docker, worker_url)
        control_fake_worker(worker_url, health_failing=True)
        try:
            await manager.start()
            await async_wait_until(
                lambda: manager.status("preload-model").state == "unhealthy",
                message="preload startup failure was not recorded",
            )
            assert docker.containers_for_model("preload-model") == []
            assert manager.readiness().status == "degraded"

            control_fake_worker(
                worker_url, health_failing=False, health_fail_count=0
            )
            await manager.maintenance_tick(run_health=True, run_idle=False)
            await async_wait_until(
                lambda: manager.status("preload-model").state == "running",
                message="unhealthy preload was not recreated",
            )
            assert len(docker.specs_for_model("preload-model")) == 2
            assert manager.readiness().status == "ok"
        finally:
            control_fake_worker(
                worker_url, health_failing=False, health_fail_count=0
            )
            await manager.stop()

    run(scenario())


def test_startup_fails_early_when_container_exits(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "exit-model")],
            startup_timeout_seconds=5.0,
            health_poll_interval_seconds=0.01,
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        docker.exit_on_start = True
        manager = make_manager(files, docker, worker_url)
        started = time.monotonic()
        try:
            await manager.start()
            with pytest.raises(WorkerStartupError) as error:
                await manager.ensure_worker("exit-model", request_id="req-exit")

            assert error.value.code == "worker_exited"
            assert "exited during startup" in str(error.value)
            assert time.monotonic() - started < 1.0
            assert docker.containers_for_model("exit-model") == []
            assert manager.status("exit-model").state == "unhealthy"
        finally:
            await manager.stop()

    run(scenario())


def test_readiness_degrades_when_docker_is_unavailable_and_recovers(
    tmp_path: Path, worker_url: str
) -> None:
    async def scenario() -> None:
        files = write_supervisor_files(
            tmp_path,
            models=[fake_model_spec(tmp_path, "lazy-model")],
            health_check_interval_seconds=60.0,
            idle_check_interval_seconds=60.0,
        )
        docker = FakeDockerClient()
        docker.list_error = DockerError("docker socket unavailable")
        manager = make_manager(files, docker, worker_url)
        try:
            await manager.start()
            assert manager.readiness().status == "degraded"

            docker.list_error = None
            route = await manager.ensure_worker("lazy-model", request_id="req-recover")
            assert manager.status("lazy-model").state == "running"
            assert manager.readiness().status == "ok"
            await manager.release_worker("lazy-model", route.lease_id)
        finally:
            await manager.stop()

    run(scenario())
