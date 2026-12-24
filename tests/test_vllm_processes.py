from __future__ import annotations

import logging
import signal
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

from asr_worker_vllm.config import WorkerConfig, parse_worker_config
from asr_worker_vllm.processes import (
    ManagedProcessSpec,
    ProcessSupervisor,
    SubprocessHandle,
    build_child_process_specs,
    build_worker_environment,
    default_spawner,
    run_child_processes,
)
from asr_worker_vllm.snapshot import SnapshotInfo, validate_snapshot
from tests.vllm_support import write_vllm_snapshot


def make_config(tmp_path: Path, **overrides: Any) -> WorkerConfig:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    values: dict[str, Any] = {
        "model_id": "voxtral-small-24b",
        "model_path": snapshot,
        "adapter": "voxtral-vllm",
        "internal_token": "secret-internal-token",
        "gpu_id": 1,
        "gpu_memory_utilization": 0.55,
        "tensor_parallel_size": 2,
        "batch_size": 4,
        "chunk_max_seconds": 3_600.0,
        "worker_id": "worker-vllm-test",
        "vllm_port": 8123,
        "vllm_startup_timeout_seconds": 120.0,
        "vllm_request_timeout_seconds": 90.0,
    }
    values.update(overrides)
    return WorkerConfig(**values)


def make_snapshot(tmp_path: Path) -> SnapshotInfo:
    return validate_snapshot(
        write_vllm_snapshot(tmp_path / "snapshot"), adapter="voxtral-vllm"
    )


def test_build_child_process_specs_derives_commands_and_environments(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    snapshot = make_snapshot(tmp_path)
    base_env = {
        "ASR_WORKER_INTERNAL_TOKEN": "secret-internal-token",
        "HF_HUB_OFFLINE": "0",
        "PATH": "/usr/bin",
    }

    vllm_spec, worker_spec = build_child_process_specs(
        config,
        snapshot,
        base_env=base_env,
        python_executable="/opt/python3",
        vllm_executable="/opt/vllm",
    )

    assert vllm_spec.name == "vllm"
    assert worker_spec.name == "worker"
    assert vllm_spec.argv == (
        "/opt/vllm",
        "serve",
        str(config.model_path),
        "--served-model-name",
        "voxtral-small-24b",
        "--tokenizer-mode",
        "mistral",
        "--config_format",
        "mistral",
        "--load_format",
        "mistral",
        "--gpu-memory-utilization",
        "0.55",
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "32768",
        "--host",
        "127.0.0.1",
        "--port",
        "8123",
    )
    assert worker_spec.argv == (
        "/opt/python3",
        "-m",
        "asr_worker_vllm.main",
        "serve",
    )

    assert "ASR_WORKER_INTERNAL_TOKEN" not in vllm_spec.env
    assert vllm_spec.env["PATH"] == "/usr/bin"
    assert vllm_spec.env["HF_HUB_OFFLINE"] == "1"
    assert vllm_spec.env["VLLM_NO_USAGE_STATS"] == "1"
    assert vllm_spec.env["VLLM_MAX_AUDIO_CLIP_FILESIZE_MB"] == "166"
    assert vllm_spec.env["VLLM_MAX_AUDIO_DECODE_DURATION_S"] == "5430"
    assert vllm_spec.env["VLLM_MAX_AUDIO_DECODE_BYTES"] == str(
        2 * 166 * 1_048_576
    )

    assert worker_spec.env["ASR_WORKER_INTERNAL_TOKEN"] == "secret-internal-token"
    assert worker_spec.env["ASR_WORKER_MODEL_ID"] == "voxtral-small-24b"
    assert worker_spec.env["ASR_WORKER_MODEL_PATH"] == str(config.model_path)
    assert worker_spec.env["ASR_WORKER_ADAPTER"] == "voxtral-vllm"
    assert worker_spec.env["ASR_WORKER_GPU_ID"] == "1"
    assert worker_spec.env["ASR_WORKER_GPU_MEMORY_UTILIZATION"] == "0.55"
    assert worker_spec.env["ASR_WORKER_TENSOR_PARALLEL_SIZE"] == "2"
    assert worker_spec.env["ASR_WORKER_BATCH_SIZE"] == "4"
    assert worker_spec.env["ASR_WORKER_CHUNK_MAX_SECONDS"] == "3600.0"
    assert worker_spec.env["ASR_WORKER_HOST"] == "0.0.0.0"
    assert worker_spec.env["ASR_WORKER_PORT"] == "9002"
    assert worker_spec.env["ASR_WORKER_ID"] == "worker-vllm-test"
    assert worker_spec.env["ASR_WORKER_LOG_LEVEL"] == "INFO"
    assert worker_spec.env["ASR_WORKER_MAX_MODEL_LEN"] == "32768"
    assert worker_spec.env["ASR_WORKER_ADAPTER_OPTIONS"] == "{}"
    assert worker_spec.env["ASR_VLLM_PORT"] == "8123"
    assert worker_spec.env["ASR_VLLM_STARTUP_TIMEOUT_SECONDS"] == "120.0"
    assert worker_spec.env["ASR_VLLM_REQUEST_TIMEOUT_SECONDS"] == "90.0"
    assert worker_spec.env["HF_HUB_OFFLINE"] == "1"


def test_manifest_adapter_options_flow_to_vllm_arg_and_worker_environment(
    tmp_path: Path,
) -> None:
    snapshot_dir = write_vllm_snapshot(tmp_path / "snapshot")
    config = parse_worker_config(
        [],
        {
            "ASR_WORKER_MODEL_ID": "voxtral-mini-3b",
            "ASR_WORKER_MODEL_PATH": str(snapshot_dir),
            "ASR_WORKER_ADAPTER": "voxtral-vllm",
            "ASR_WORKER_INTERNAL_TOKEN": "token",
            "ASR_WORKER_ADAPTER_OPTIONS": (
                '{"batch_size": 2, "max_model_len": 16384}'
            ),
        },
    )
    snapshot = validate_snapshot(snapshot_dir, adapter="voxtral-vllm")

    vllm_spec, worker_spec = build_child_process_specs(
        config, snapshot, base_env={}
    )

    max_index = vllm_spec.argv.index("--max-model-len")
    assert vllm_spec.argv[max_index + 1] == "16384"
    assert worker_spec.env["ASR_WORKER_MAX_MODEL_LEN"] == "16384"
    assert worker_spec.env["ASR_WORKER_BATCH_SIZE"] == "2"


def test_build_worker_environment_forces_offline_and_does_not_mutate_base(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    base_env = {"HF_HUB_OFFLINE": "0", "ASR_VLLM_PORT": "1"}

    env = build_worker_environment(config, base_env=base_env)

    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["VLLM_NO_USAGE_STATS"] == "1"
    assert env["ASR_VLLM_PORT"] == "8123"
    assert base_env == {"HF_HUB_OFFLINE": "0", "ASR_VLLM_PORT": "1"}


class FakeProcessHandle:
    def __init__(
        self,
        pid: int,
        *,
        exit_after_polls: int | None = None,
        exit_code: int = 0,
        exit_on_signal: bool = True,
        ignore_terminate: bool = False,
    ) -> None:
        self._pid = pid
        self._exit_after_polls = exit_after_polls
        self._exit_code_on_poll = exit_code
        self._exit_on_signal = exit_on_signal
        self._ignore_terminate = ignore_terminate
        self._polls = 0
        self._exit_code: int | None = None
        self.signals: list[int] = []
        self.terminate_calls = 0
        self.kill_calls = 0
        self.wait_calls: list[float | None] = []

    @property
    def pid(self) -> int:
        return self._pid

    def poll(self) -> int | None:
        self._polls += 1
        if (
            self._exit_code is None
            and self._exit_after_polls is not None
            and self._polls >= self._exit_after_polls
        ):
            self._exit_code = self._exit_code_on_poll
        return self._exit_code

    def send_signal(self, signum: int) -> None:
        self.signals.append(signum)
        if self._exit_on_signal:
            self._exit_code = 0

    def terminate(self) -> None:
        self.terminate_calls += 1
        if not self._ignore_terminate:
            self.send_signal(signal.SIGTERM)

    def kill(self) -> None:
        self.kill_calls += 1
        self._exit_code = -9

    def wait(self, timeout: float | None = None) -> int:
        self.wait_calls.append(timeout)
        if self._exit_code is None:
            self._exit_code = -9
        return self._exit_code


def test_process_supervisor_launches_children_and_forwards_shutdown_signal(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = make_config(tmp_path)
    handles: list[FakeProcessHandle] = []
    spawned: list[ManagedProcessSpec] = []
    trigger_errors: list[BaseException] = []

    def spawn(spec: ManagedProcessSpec) -> FakeProcessHandle:
        handle = FakeProcessHandle(100 + len(handles))
        handles.append(handle)
        spawned.append(spec)
        return handle

    def send_signal() -> None:
        try:
            time.sleep(0.03)
            import os

            os.kill(os.getpid(), signal.SIGTERM)
        except BaseException as exc:  # pragma: no cover - surfaced below
            trigger_errors.append(exc)

    original_spawn = spawn

    def timing_spawn(spec: ManagedProcessSpec) -> FakeProcessHandle:
        handle = original_spawn(spec)
        if len(spawned) == 1:
            threading.Thread(target=send_signal, daemon=True).start()
        return handle

    with caplog.at_level(logging.INFO, logger="asr_worker_vllm.processes"):
        supervisor = ProcessSupervisor(
            (
                ManagedProcessSpec("vllm", ("vllm", "serve"), {}),
                ManagedProcessSpec("worker", ("python", "-m", "worker"), {}),
            ),
            spawn=timing_spawn,
            poll_interval_seconds=0.005,
            shutdown_timeout_seconds=0.5,
            log_context={"worker_id": config.worker_id, "model_id": config.model_id},
        )
        exit_code = supervisor.run()

    assert trigger_errors == []
    assert exit_code == 0
    assert [spec.name for spec in spawned] == ["vllm", "worker"]
    assert [handle.pid for handle in handles] == [100, 101]
    assert [handle.signals for handle in handles] == [[signal.SIGTERM], [signal.SIGTERM]]
    events = [getattr(record, "event", None) for record in caplog.records]
    assert events.count("worker.child.started") == 2
    assert "worker.signal.received" in events
    assert events.count("worker.child.stopping") == 2


def test_child_crash_stops_sibling_and_returns_nonzero_exit_code(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    handles: list[FakeProcessHandle] = []

    def spawn(spec: ManagedProcessSpec) -> FakeProcessHandle:
        if spec.name == "vllm":
            handle = FakeProcessHandle(
                200, exit_after_polls=1, exit_code=137
            )
        else:
            handle = FakeProcessHandle(201)
        handles.append(handle)
        return handle

    with caplog.at_level(logging.ERROR, logger="asr_worker_vllm.processes"):
        exit_code = ProcessSupervisor(
            (
                ManagedProcessSpec("vllm", ("vllm", "serve"), {}),
                ManagedProcessSpec("worker", ("python", "worker"), {}),
            ),
            spawn=spawn,
            poll_interval_seconds=0.005,
            shutdown_timeout_seconds=0.5,
        ).run()

    assert exit_code == 137
    vllm_handle, worker_handle = handles
    assert vllm_handle.terminate_calls == 0
    assert worker_handle.terminate_calls == 1
    failed = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "worker.child.failed"
    ]
    assert len(failed) == 1
    assert getattr(failed[0], "child", None) == "vllm"
    assert getattr(failed[0], "exit_code", None) == 137


def test_unexpected_zero_exit_child_is_reported_as_failure(tmp_path: Path) -> None:
    handles: list[FakeProcessHandle] = []

    def spawn(spec: ManagedProcessSpec) -> FakeProcessHandle:
        if spec.name == "vllm":
            handle = FakeProcessHandle(300, exit_after_polls=1, exit_code=0)
        else:
            handle = FakeProcessHandle(301)
        handles.append(handle)
        return handle

    exit_code = ProcessSupervisor(
        (
            ManagedProcessSpec("vllm", ("vllm", "serve"), {}),
            ManagedProcessSpec("worker", ("python", "worker"), {}),
        ),
        spawn=spawn,
        poll_interval_seconds=0.005,
        shutdown_timeout_seconds=0.5,
    ).run()

    assert exit_code == 1
    assert handles[1].terminate_calls == 1


def test_spawn_failure_stops_already_started_children_and_returns_nonzero(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    started = FakeProcessHandle(400)

    def spawn(spec: ManagedProcessSpec) -> FakeProcessHandle:
        if spec.name == "vllm":
            return started
        raise RuntimeError("vllm executable not found")

    with caplog.at_level(logging.ERROR, logger="asr_worker_vllm.processes"):
        exit_code = ProcessSupervisor(
            (
                ManagedProcessSpec("vllm", ("vllm", "serve"), {}),
                ManagedProcessSpec("worker", ("python", "worker"), {}),
            ),
            spawn=spawn,
            poll_interval_seconds=0.005,
            shutdown_timeout_seconds=0.5,
        ).run()

    assert exit_code == 1
    assert started.terminate_calls == 1
    failed = [
        record
        for record in caplog.records
        if getattr(record, "event", None) == "worker.child.spawn_failed"
    ]
    assert len(failed) == 1
    assert getattr(failed[0], "child", None) == "worker"
    assert "vllm executable not found" in getattr(failed[0], "error", "")


def test_forced_kill_after_shutdown_timeout_is_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    handles: list[FakeProcessHandle] = []

    def spawn(spec: ManagedProcessSpec) -> FakeProcessHandle:
        if spec.name == "vllm":
            handle = FakeProcessHandle(500, exit_after_polls=1, exit_code=143)
        else:
            handle = FakeProcessHandle(501, ignore_terminate=True)
        handles.append(handle)
        return handle

    with caplog.at_level(logging.INFO, logger="asr_worker_vllm.processes"):
        exit_code = ProcessSupervisor(
            (
                ManagedProcessSpec("vllm", ("vllm", "serve"), {}),
                ManagedProcessSpec("worker", ("python", "worker"), {}),
            ),
            spawn=spawn,
            poll_interval_seconds=0.005,
            shutdown_timeout_seconds=0.03,
        ).run()

    assert exit_code == 143
    worker = handles[1]
    assert worker.terminate_calls == 1
    assert worker.kill_calls == 1
    assert worker.wait_calls == [1.0]
    events = [getattr(record, "event", None) for record in caplog.records]
    assert "worker.child.killing" in events


def test_real_subprocess_supervisor_terminates_sibling_after_child_failure() -> None:
    failing_child = ManagedProcessSpec(
        name="failing",
        argv=(
            sys.executable,
            "-c",
            "import sys, time; time.sleep(0.05); sys.exit(7)",
        ),
        env={"PYTHONUNBUFFERED": "1"},
    )
    sibling_child = ManagedProcessSpec(
        name="sibling",
        argv=(
            sys.executable,
            "-c",
            (
                "import signal, sys, time; "
                "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); "
                "time.sleep(5)"
            ),
        ),
        env={"PYTHONUNBUFFERED": "1"},
    )
    supervisor = ProcessSupervisor(
        (failing_child, sibling_child),
        poll_interval_seconds=0.01,
        shutdown_timeout_seconds=1.0,
    )

    exit_code = supervisor.run()

    assert exit_code == 7


def test_subprocess_handle_and_default_spawner_terminate_process() -> None:
    spec = ManagedProcessSpec(
        name="sleeper",
        argv=(
            sys.executable,
            "-c",
            (
                "import signal, sys, time; "
                "signal.signal(signal.SIGTERM, lambda *_: sys.exit(0)); "
                "time.sleep(5)"
            ),
        ),
        env={"PYTHONUNBUFFERED": "1"},
    )
    handle = default_spawner(spec)
    assert isinstance(handle, SubprocessHandle)
    assert handle.pid > 0
    assert handle.poll() is None

    handle.terminate()
    assert handle.wait(timeout=5.0) in (0, -signal.SIGTERM)
    assert handle.poll() is not None


def test_run_child_processes_uses_derived_child_specs_and_reports_failure(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    config = make_config(tmp_path)
    snapshot = make_snapshot(tmp_path)
    captured: list[ManagedProcessSpec] = []

    def spawn(spec: ManagedProcessSpec) -> FakeProcessHandle:
        captured.append(spec)
        if spec.name == "vllm":
            return FakeProcessHandle(600, exit_after_polls=1, exit_code=12)
        return FakeProcessHandle(601)

    with caplog.at_level(logging.ERROR, logger="asr_worker_vllm.processes"):
        exit_code = run_child_processes(
            config,
            snapshot,
            spawn=spawn,
            poll_interval_seconds=0.005,
            shutdown_timeout_seconds=0.5,
        )

    assert exit_code == 12
    assert [spec.name for spec in captured] == ["vllm", "worker"]
    assert captured[0].argv[1:3] == ("serve", str(config.model_path))
    assert captured[1].argv[1:] == ("-m", "asr_worker_vllm.main", "serve")
    assert captured[0].env.get("VLLM_NO_USAGE_STATS") == "1"
    assert captured[1].env["ASR_WORKER_INTERNAL_TOKEN"] == "secret-internal-token"
