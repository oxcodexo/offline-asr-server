"""Environment and command-line configuration for the vLLM worker."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import overload

from asr_logging import register_secret
from asr_worker_vllm.errors import InvalidAdapterOptionsError
from asr_worker_vllm.parsing import parse_manifest_adapter_options
from asr_worker_vllm.snapshot import REQUIRED_SNAPSHOT_FILES

DEFAULT_GPU_ID = 0
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
DEFAULT_TENSOR_PARALLEL_SIZE = 1
MAX_TENSOR_PARALLEL_SIZE = 64
DEFAULT_BATCH_SIZE = 8
MAX_BATCH_SIZE = 128
DEFAULT_CHUNK_MAX_SECONDS = 30.0
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 9002
DEFAULT_VLLM_PORT = 8000
DEFAULT_VLLM_STARTUP_TIMEOUT_SECONDS = 300.0
DEFAULT_VLLM_REQUEST_TIMEOUT_SECONDS = 300.0
DEFAULT_WORKER_ID = "worker-vllm"
DEFAULT_LOG_LEVEL = "INFO"

LOG_LEVELS = {
    "DEBUG": "DEBUG",
    "INFO": "INFO",
    "WARNING": "WARNING",
    "WARN": "WARNING",
    "ERROR": "ERROR",
    "CRITICAL": "CRITICAL",
    "FATAL": "CRITICAL",
}


class WorkerConfigError(ValueError):
    """The worker configuration is missing or invalid."""


@dataclass(frozen=True)
class WorkerConfig:
    model_id: str
    model_path: Path
    adapter: str
    internal_token: str
    gpu_id: int = DEFAULT_GPU_ID
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION
    tensor_parallel_size: int = DEFAULT_TENSOR_PARALLEL_SIZE
    batch_size: int = DEFAULT_BATCH_SIZE
    max_model_len: int | None = None
    chunk_max_seconds: float = DEFAULT_CHUNK_MAX_SECONDS
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    vllm_port: int = DEFAULT_VLLM_PORT
    vllm_startup_timeout_seconds: float = DEFAULT_VLLM_STARTUP_TIMEOUT_SECONDS
    vllm_request_timeout_seconds: float = DEFAULT_VLLM_REQUEST_TIMEOUT_SECONDS
    worker_id: str = DEFAULT_WORKER_ID
    log_level: str = DEFAULT_LOG_LEVEL

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must not be blank")
        if not isinstance(self.model_path, Path):
            object.__setattr__(self, "model_path", Path(self.model_path))
        if not self.model_path.is_absolute():
            raise ValueError("model_path must be an absolute path")
        if self.adapter != "voxtral-vllm":
            raise ValueError("adapter must be 'voxtral-vllm'")
        if (
            not isinstance(self.internal_token, str)
            or not self.internal_token.strip()
        ):
            raise ValueError("internal_token must not be blank")
        if (
            not isinstance(self.gpu_id, int)
            or isinstance(self.gpu_id, bool)
            or self.gpu_id < 0
        ):
            raise ValueError("gpu_id must be a non-negative integer")
        if (
            isinstance(self.gpu_memory_utilization, bool)
            or not isinstance(self.gpu_memory_utilization, (int, float))
            or not math.isfinite(float(self.gpu_memory_utilization))
            or not 0 < float(self.gpu_memory_utilization) <= 1
        ):
            raise ValueError(
                "gpu_memory_utilization must be greater than 0 and at most 1"
            )
        if (
            not isinstance(self.tensor_parallel_size, int)
            or isinstance(self.tensor_parallel_size, bool)
            or not 1 <= self.tensor_parallel_size <= MAX_TENSOR_PARALLEL_SIZE
        ):
            raise ValueError(
                "tensor_parallel_size must be an integer between 1 and "
                f"{MAX_TENSOR_PARALLEL_SIZE}"
            )
        if (
            not isinstance(self.batch_size, int)
            or isinstance(self.batch_size, bool)
            or not 1 <= self.batch_size <= MAX_BATCH_SIZE
        ):
            raise ValueError(
                f"batch_size must be an integer between 1 and {MAX_BATCH_SIZE}"
            )
        if self.max_model_len is not None and (
            not isinstance(self.max_model_len, int)
            or isinstance(self.max_model_len, bool)
            or not 1 <= self.max_model_len <= 1_048_576
        ):
            raise ValueError(
                "max_model_len must be an integer between 1 and 1048576"
            )
        if (
            isinstance(self.chunk_max_seconds, bool)
            or not isinstance(self.chunk_max_seconds, (int, float))
            or not math.isfinite(float(self.chunk_max_seconds))
            or float(self.chunk_max_seconds) <= 0
        ):
            raise ValueError("chunk_max_seconds must be a positive number")
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must not be blank")
        if (
            not isinstance(self.port, int)
            or isinstance(self.port, bool)
            or not 1 <= self.port <= 65535
        ):
            raise ValueError("port must be an integer between 1 and 65535")
        if (
            not isinstance(self.vllm_port, int)
            or isinstance(self.vllm_port, bool)
            or not 1 <= self.vllm_port <= 65535
        ):
            raise ValueError(
                "vllm_port must be an integer between 1 and 65535"
            )
        for field_name in (
            "vllm_startup_timeout_seconds",
            "vllm_request_timeout_seconds",
        ):
            value = getattr(self, field_name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
                or float(value) <= 0
            ):
                raise ValueError(f"{field_name} must be a positive number")
        if not isinstance(self.worker_id, str) or not self.worker_id.strip():
            raise ValueError("worker_id must not be blank")
        normalized_level = (
            self.log_level.upper() if isinstance(self.log_level, str) else ""
        )
        if normalized_level not in LOG_LEVELS:
            known = ", ".join(sorted(set(LOG_LEVELS.values())))
            raise ValueError(f"log_level must be one of: {known}")
        object.__setattr__(self, "log_level", LOG_LEVELS[normalized_level])

    @property
    def vllm_base_url(self) -> str:
        return f"http://127.0.0.1:{self.vllm_port}"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the vLLM ASR worker")
    parser.add_argument("--model-id")
    parser.add_argument("--model-path")
    parser.add_argument("--adapter")
    parser.add_argument("--token", dest="internal_token")
    parser.add_argument("--gpu-id")
    parser.add_argument("--gpu-memory-utilization")
    parser.add_argument("--tensor-parallel-size")
    parser.add_argument("--batch-size")
    parser.add_argument("--max-model-len")
    parser.add_argument("--chunk-max-seconds")
    parser.add_argument("--host")
    parser.add_argument("--port")
    parser.add_argument("--vllm-port")
    parser.add_argument("--vllm-startup-timeout")
    parser.add_argument("--vllm-request-timeout")
    parser.add_argument("--worker-id")
    parser.add_argument("--log-level")
    parser.add_argument("--adapter-options")
    return parser


def _value(
    cli_value: str | None,
    env: Mapping[str, str],
    *,
    env_name: str,
    required: bool = False,
) -> str | None:
    if cli_value is not None:
        return cli_value
    raw = env.get(env_name)
    if raw is None or (required and not raw.strip()):
        if required:
            raise WorkerConfigError(
                f"missing required environment variable {env_name}"
            )
        return None
    return raw


@overload
def _parse_int(value: str | None, *, name: str, default: int) -> int: ...


@overload
def _parse_int(
    value: str | None, *, name: str, default: None
) -> int | None: ...


def _parse_int(
    value: str | None, *, name: str, default: int | None
) -> int | None:
    if value is None:
        return default
    try:
        return int(value.strip())
    except ValueError:
        raise WorkerConfigError(f"invalid {name}: expected an integer") from None


def _parse_float(
    value: str | None, *, name: str, default: float
) -> float:
    if value is None:
        return default
    try:
        return float(value.strip())
    except ValueError:
        raise WorkerConfigError(f"invalid {name}: expected a number") from None


def _parse_adapter_options(
    cli_value: str | None,
    env: Mapping[str, str],
) -> tuple[int | None, int | None]:
    raw = cli_value if cli_value is not None else env.get("ASR_WORKER_ADAPTER_OPTIONS")
    if raw is None or not raw.strip():
        return None, None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        raise WorkerConfigError(
            "invalid ASR_WORKER_ADAPTER_OPTIONS: expected a JSON object"
        ) from None
    if not isinstance(payload, dict):
        raise WorkerConfigError(
            "invalid ASR_WORKER_ADAPTER_OPTIONS: expected a JSON object"
        )
    try:
        parsed = parse_manifest_adapter_options(payload)
    except InvalidAdapterOptionsError as exc:
        raise WorkerConfigError(
            f"invalid ASR_WORKER_ADAPTER_OPTIONS: {exc.message}"
        ) from None
    return parsed.batch_size, parsed.max_model_len


def parse_worker_config(
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> WorkerConfig:
    """Parse worker settings from CLI overrides and ``ASR_WORKER_*`` variables."""

    args = _build_parser().parse_args(argv)
    environ = os.environ if env is None else env

    model_id = _value(
        args.model_id,
        environ,
        env_name="ASR_WORKER_MODEL_ID",
        required=True,
    )
    model_path_raw = _value(
        args.model_path,
        environ,
        env_name="ASR_WORKER_MODEL_PATH",
        required=True,
    )
    adapter = _value(
        args.adapter,
        environ,
        env_name="ASR_WORKER_ADAPTER",
        required=True,
    )
    internal_token = _value(
        args.internal_token,
        environ,
        env_name="ASR_WORKER_INTERNAL_TOKEN",
        required=True,
    )
    gpu_id_raw = _value(args.gpu_id, environ, env_name="ASR_WORKER_GPU_ID")
    utilization_raw = _value(
        args.gpu_memory_utilization,
        environ,
        env_name="ASR_WORKER_GPU_MEMORY_UTILIZATION",
    )
    parallel_raw = _value(
        args.tensor_parallel_size,
        environ,
        env_name="ASR_WORKER_TENSOR_PARALLEL_SIZE",
    )
    manifest_batch_size, manifest_max_model_len = _parse_adapter_options(
        args.adapter_options, environ
    )
    batch_size_raw = _value(
        args.batch_size,
        environ,
        env_name="ASR_WORKER_BATCH_SIZE",
    )
    max_model_len_raw = _value(
        args.max_model_len,
        environ,
        env_name="ASR_WORKER_MAX_MODEL_LEN",
    )
    chunk_max_raw = _value(
        args.chunk_max_seconds,
        environ,
        env_name="ASR_WORKER_CHUNK_MAX_SECONDS",
    )
    host = _value(args.host, environ, env_name="ASR_WORKER_HOST")
    if host is None:
        host = DEFAULT_HOST
    port_raw = _value(args.port, environ, env_name="ASR_WORKER_PORT")
    vllm_port_raw = _value(
        args.vllm_port, environ, env_name="ASR_VLLM_PORT"
    )
    startup_timeout_raw = _value(
        args.vllm_startup_timeout,
        environ,
        env_name="ASR_VLLM_STARTUP_TIMEOUT_SECONDS",
    )
    request_timeout_raw = _value(
        args.vllm_request_timeout,
        environ,
        env_name="ASR_VLLM_REQUEST_TIMEOUT_SECONDS",
    )
    worker_id = _value(args.worker_id, environ, env_name="ASR_WORKER_ID")
    if worker_id is None:
        worker_id = DEFAULT_WORKER_ID
    log_level = _value(
        args.log_level, environ, env_name="ASR_WORKER_LOG_LEVEL"
    )
    if log_level is None:
        log_level = DEFAULT_LOG_LEVEL

    batch_default = (
        manifest_batch_size if manifest_batch_size is not None else DEFAULT_BATCH_SIZE
    )
    max_model_len_default = (
        manifest_max_model_len if manifest_max_model_len is not None else None
    )

    field_env_names = {
        "model_id": "ASR_WORKER_MODEL_ID",
        "model_path": "ASR_WORKER_MODEL_PATH",
        "adapter": "ASR_WORKER_ADAPTER",
        "internal_token": "ASR_WORKER_INTERNAL_TOKEN",
        "gpu_id": "ASR_WORKER_GPU_ID",
        "gpu_memory_utilization": "ASR_WORKER_GPU_MEMORY_UTILIZATION",
        "tensor_parallel_size": "ASR_WORKER_TENSOR_PARALLEL_SIZE",
        "batch_size": "ASR_WORKER_BATCH_SIZE",
        "max_model_len": "ASR_WORKER_MAX_MODEL_LEN",
        "chunk_max_seconds": "ASR_WORKER_CHUNK_MAX_SECONDS",
        "host": "ASR_WORKER_HOST",
        "port": "ASR_WORKER_PORT",
        "vllm_port": "ASR_VLLM_PORT",
        "vllm_startup_timeout_seconds": "ASR_VLLM_STARTUP_TIMEOUT_SECONDS",
        "vllm_request_timeout_seconds": "ASR_VLLM_REQUEST_TIMEOUT_SECONDS",
        "worker_id": "ASR_WORKER_ID",
        "log_level": "ASR_WORKER_LOG_LEVEL",
    }
    try:
        worker_config = WorkerConfig(
            model_id=model_id or "",
            model_path=Path(model_path_raw or ""),
            adapter=adapter or "",
            internal_token=internal_token or "",
            gpu_id=_parse_int(
                gpu_id_raw, name="ASR_WORKER_GPU_ID", default=DEFAULT_GPU_ID
            ),
            gpu_memory_utilization=_parse_float(
                utilization_raw,
                name="ASR_WORKER_GPU_MEMORY_UTILIZATION",
                default=DEFAULT_GPU_MEMORY_UTILIZATION,
            ),
            tensor_parallel_size=_parse_int(
                parallel_raw,
                name="ASR_WORKER_TENSOR_PARALLEL_SIZE",
                default=DEFAULT_TENSOR_PARALLEL_SIZE,
            ),
            batch_size=_parse_int(
                batch_size_raw, name="ASR_WORKER_BATCH_SIZE", default=batch_default
            ),
            max_model_len=_parse_int(
                max_model_len_raw,
                name="ASR_WORKER_MAX_MODEL_LEN",
                default=max_model_len_default,
            ),
            chunk_max_seconds=_parse_float(
                chunk_max_raw,
                name="ASR_WORKER_CHUNK_MAX_SECONDS",
                default=DEFAULT_CHUNK_MAX_SECONDS,
            ),
            host=host,
            port=_parse_int(
                port_raw, name="ASR_WORKER_PORT", default=DEFAULT_PORT
            ),
            vllm_port=_parse_int(
                vllm_port_raw, name="ASR_VLLM_PORT", default=DEFAULT_VLLM_PORT
            ),
            vllm_startup_timeout_seconds=_parse_float(
                startup_timeout_raw,
                name="ASR_VLLM_STARTUP_TIMEOUT_SECONDS",
                default=DEFAULT_VLLM_STARTUP_TIMEOUT_SECONDS,
            ),
            vllm_request_timeout_seconds=_parse_float(
                request_timeout_raw,
                name="ASR_VLLM_REQUEST_TIMEOUT_SECONDS",
                default=DEFAULT_VLLM_REQUEST_TIMEOUT_SECONDS,
            ),
            worker_id=worker_id,
            log_level=log_level,
        )
        register_secret(worker_config.internal_token)
        return worker_config
    except WorkerConfigError:
        raise
    except ValueError as exc:
        message = str(exc)
        field_name = next(
            (name for name in field_env_names if message.startswith(name)),
            None,
        )
        if field_name is not None:
            env_name = field_env_names[field_name]
            raise WorkerConfigError(f"invalid {env_name}: {message}") from None
        raise WorkerConfigError(f"invalid worker configuration: {message}") from None


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CHUNK_MAX_SECONDS",
    "DEFAULT_GPU_ID",
    "DEFAULT_GPU_MEMORY_UTILIZATION",
    "DEFAULT_HOST",
    "DEFAULT_LOG_LEVEL",
    "DEFAULT_PORT",
    "DEFAULT_TENSOR_PARALLEL_SIZE",
    "DEFAULT_VLLM_PORT",
    "DEFAULT_VLLM_REQUEST_TIMEOUT_SECONDS",
    "DEFAULT_VLLM_STARTUP_TIMEOUT_SECONDS",
    "DEFAULT_WORKER_ID",
    "MAX_BATCH_SIZE",
    "MAX_TENSOR_PARALLEL_SIZE",
    "REQUIRED_SNAPSHOT_FILES",
    "WorkerConfig",
    "WorkerConfigError",
    "parse_worker_config",
]
