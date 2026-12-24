"""Child-process supervision for the vLLM worker entrypoint."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import FrameType
from typing import Any, Protocol

from asr_worker_vllm.config import WorkerConfig
from asr_worker_vllm.runtime import (
    build_vllm_environment,
    build_vllm_serve_command,
    configure_offline_environment,
    effective_max_model_len,
)
from asr_worker_vllm.snapshot import SnapshotInfo

COMPONENT = "worker-vllm"
logger = logging.getLogger("asr_worker_vllm.processes")

DEFAULT_SHUTDOWN_TIMEOUT_SECONDS = 10.0
DEFAULT_POLL_INTERVAL_SECONDS = 0.05


@dataclass(frozen=True)
class ManagedProcessSpec:
    """One child process launched by the worker entrypoint."""

    name: str
    argv: tuple[str, ...]
    env: Mapping[str, str]


class ProcessHandle(Protocol):
    @property
    def pid(self) -> int: ...

    def poll(self) -> int | None: ...

    def send_signal(self, signum: int) -> None: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...

    def wait(self, timeout: float | None = None) -> int: ...


class SubprocessHandle:
    """Thin wrapper that signals a child's whole process group."""

    def __init__(self, process: subprocess.Popen[bytes]) -> None:
        self._process = process

    @property
    def pid(self) -> int:
        return int(self._process.pid)

    def poll(self) -> int | None:
        return self._process.poll()

    def send_signal(self, signum: int) -> None:
        try:
            os.killpg(self._process.pid, signum)
        except ProcessLookupError:
            return
        except OSError:
            if self._process.poll() is None:
                self._process.send_signal(signum)

    def terminate(self) -> None:
        self.send_signal(signal.SIGTERM)

    def kill(self) -> None:
        self.send_signal(signal.SIGKILL)

    def wait(self, timeout: float | None = None) -> int:
        return int(self._process.wait(timeout=timeout))


Spawner = Callable[[ManagedProcessSpec], ProcessHandle]


def default_spawner(spec: ManagedProcessSpec) -> ProcessHandle:
    """Launch a child in its own process group with inherited stdio."""

    process = subprocess.Popen(
        list(spec.argv),
        env=dict(spec.env),
        start_new_session=True,
    )
    return SubprocessHandle(process)


def build_worker_environment(
    config: WorkerConfig,
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the environment for the worker API child process."""

    env = dict(os.environ if base_env is None else base_env)
    configure_offline_environment(env)
    env.update(
        {
            "ASR_WORKER_MODEL_ID": config.model_id,
            "ASR_WORKER_MODEL_PATH": str(config.model_path),
            "ASR_WORKER_ADAPTER": config.adapter,
            "ASR_WORKER_INTERNAL_TOKEN": config.internal_token,
            "ASR_WORKER_GPU_ID": str(config.gpu_id),
            "ASR_WORKER_GPU_MEMORY_UTILIZATION": str(
                config.gpu_memory_utilization
            ),
            "ASR_WORKER_TENSOR_PARALLEL_SIZE": str(config.tensor_parallel_size),
            "ASR_WORKER_BATCH_SIZE": str(config.batch_size),
            "ASR_WORKER_CHUNK_MAX_SECONDS": str(config.chunk_max_seconds),
            "ASR_WORKER_HOST": config.host,
            "ASR_WORKER_PORT": str(config.port),
            "ASR_WORKER_ID": config.worker_id,
            "ASR_WORKER_LOG_LEVEL": config.log_level,
            "ASR_WORKER_ADAPTER_OPTIONS": json.dumps(
                {}, sort_keys=True, separators=(",", ":")
            ),
            "ASR_VLLM_PORT": str(config.vllm_port),
            "ASR_VLLM_STARTUP_TIMEOUT_SECONDS": str(
                config.vllm_startup_timeout_seconds
            ),
            "ASR_VLLM_REQUEST_TIMEOUT_SECONDS": str(
                config.vllm_request_timeout_seconds
            ),
        }
    )
    return env


def build_child_process_specs(
    config: WorkerConfig,
    snapshot: SnapshotInfo,
    *,
    base_env: Mapping[str, str] | None = None,
    python_executable: str = sys.executable,
    vllm_executable: str = "vllm",
) -> tuple[ManagedProcessSpec, ManagedProcessSpec]:
    """Build the internal vLLM server and worker API child commands."""

    vllm_env = build_vllm_environment(config, base_env=base_env)
    vllm_env.pop("ASR_WORKER_INTERNAL_TOKEN", None)
    worker_env = build_worker_environment(config, base_env=base_env)
    max_model_len = effective_max_model_len(config, snapshot)
    worker_env["ASR_WORKER_MAX_MODEL_LEN"] = str(max_model_len)

    vllm_command = build_vllm_serve_command(config, snapshot)
    if vllm_command:
        vllm_command[0] = vllm_executable
    vllm_spec = ManagedProcessSpec(
        name="vllm",
        argv=tuple(vllm_command),
        env=vllm_env,
    )
    worker_spec = ManagedProcessSpec(
        name="worker",
        argv=(python_executable, "-m", "asr_worker_vllm.main", "serve"),
        env=worker_env,
    )
    return vllm_spec, worker_spec


class ProcessSupervisor:
    """Run child processes, forward signals, and fail if any child exits."""

    def __init__(
        self,
        specs: Sequence[ManagedProcessSpec],
        *,
        spawn: Spawner = default_spawner,
        poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
        shutdown_timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
        logger_instance: logging.Logger | None = None,
        log_context: Mapping[str, Any] | None = None,
    ) -> None:
        if not specs:
            raise ValueError("at least one child process spec is required")
        if poll_interval_seconds <= 0:
            raise ValueError("poll_interval_seconds must be positive")
        if shutdown_timeout_seconds < 0:
            raise ValueError("shutdown_timeout_seconds must not be negative")
        self._specs = tuple(specs)
        self._spawn = spawn
        self._poll_interval_seconds = poll_interval_seconds
        self._shutdown_timeout_seconds = shutdown_timeout_seconds
        self._logger = logger_instance if logger_instance is not None else logger
        self._log_context = dict(log_context or {})

    def _extra(self, **values: Any) -> dict[str, Any]:
        return {
            "component": COMPONENT,
            **self._log_context,
            **values,
        }

    def _stop_processes(
        self,
        handles: Mapping[str, ProcessHandle],
        *,
        signum: int | None,
        reason: str,
    ) -> None:
        for name, handle in handles.items():
            if handle.poll() is not None:
                continue
            self._logger.info(
                "stopping worker child process",
                extra=self._extra(
                    event="worker.child.stopping",
                    child=name,
                    signal=signum,
                    reason=reason,
                ),
            )
            try:
                if signum is not None:
                    handle.send_signal(signum)
                else:
                    handle.terminate()
            except OSError:
                continue

        deadline = time.monotonic() + self._shutdown_timeout_seconds
        while True:
            alive = [
                (name, handle)
                for name, handle in handles.items()
                if handle.poll() is None
            ]
            if not alive:
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            time.sleep(min(self._poll_interval_seconds, remaining))

        for name, handle in alive:
            self._logger.warning(
                "force killing worker child process",
                extra=self._extra(
                    event="worker.child.killing",
                    child=name,
                    reason=reason,
                ),
            )
            with contextlib.suppress(OSError):
                handle.kill()
        for name, handle in alive:
            try:
                handle.wait(timeout=1.0)
            except (subprocess.TimeoutExpired, OSError):
                self._logger.error(
                    "worker child process did not exit after kill",
                    extra=self._extra(
                        event="worker.child.kill_failed",
                        child=name,
                        reason=reason,
                    ),
                )

    def run(self) -> int:
        """Start all children and return zero only on requested shutdown."""

        handles: dict[str, ProcessHandle] = {}
        received_signals: list[int] = []
        prior_handlers: dict[int, Any] = {}
        can_install_handlers = (
            threading.current_thread() is threading.main_thread()
        )

        def handle_signal(signum: int, _frame: FrameType | None) -> None:
            if not received_signals:
                received_signals.append(signum)

        if can_install_handlers:
            for handler_signal in (signal.SIGTERM, signal.SIGINT):
                prior_handlers[handler_signal] = signal.getsignal(handler_signal)
                signal.signal(handler_signal, handle_signal)

        try:
            for spec in self._specs:
                try:
                    handle = self._spawn(spec)
                except Exception as exc:
                    self._logger.error(
                        "failed to launch worker child process",
                        extra=self._extra(
                            event="worker.child.spawn_failed",
                            child=spec.name,
                            error=str(exc),
                        ),
                    )
                    self._stop_processes(
                        handles,
                        signum=None,
                        reason="spawn_failed",
                    )
                    return 1
                handles[spec.name] = handle
                self._logger.info(
                    "launched worker child process",
                    extra=self._extra(
                        event="worker.child.started",
                        child=spec.name,
                        pid=handle.pid,
                    ),
                )

            while True:
                if received_signals:
                    shutdown_signal = received_signals[0]
                    self._logger.info(
                        "worker entrypoint received shutdown signal",
                        extra=self._extra(
                            event="worker.signal.received",
                            signal=shutdown_signal,
                        ),
                    )
                    self._stop_processes(
                        handles,
                        signum=shutdown_signal,
                        reason="signal",
                    )
                    return 0

                for spec in self._specs:
                    handle = handles[spec.name]
                    exit_code = handle.poll()
                    if exit_code is None:
                        continue
                    self._logger.error(
                        "worker child process exited unexpectedly",
                        extra=self._extra(
                            event="worker.child.failed",
                            child=spec.name,
                            exit_code=exit_code,
                        ),
                    )
                    self._stop_processes(
                        handles,
                        signum=None,
                        reason="child_failed",
                    )
                    return exit_code if exit_code > 0 else 1

                time.sleep(self._poll_interval_seconds)
        finally:
            if can_install_handlers:
                for registered_signal, handler in prior_handlers.items():
                    signal.signal(registered_signal, handler)


def run_child_processes(
    config: WorkerConfig,
    snapshot: SnapshotInfo,
    *,
    spawn: Spawner = default_spawner,
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS,
    shutdown_timeout_seconds: float = DEFAULT_SHUTDOWN_TIMEOUT_SECONDS,
) -> int:
    """Build and supervise the internal vLLM and worker API children."""

    specs = build_child_process_specs(config, snapshot)
    supervisor = ProcessSupervisor(
        specs,
        spawn=spawn,
        poll_interval_seconds=poll_interval_seconds,
        shutdown_timeout_seconds=shutdown_timeout_seconds,
        log_context={
            "worker_id": config.worker_id,
            "model_id": config.model_id,
            "adapter": config.adapter,
        },
    )
    return supervisor.run()


__all__ = [
    "ManagedProcessSpec",
    "ProcessHandle",
    "ProcessSupervisor",
    "Spawner",
    "SubprocessHandle",
    "build_child_process_specs",
    "build_worker_environment",
    "default_spawner",
    "run_child_processes",
]
