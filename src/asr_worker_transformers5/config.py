"""Environment and command-line configuration for the transformers5 worker."""

from __future__ import annotations

import argparse
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from asr_logging import register_secret
from asr_worker_transformers5.errors import InvalidAdapterOptionsError
from asr_worker_transformers5.parsing import (
    KNOWN_ADAPTERS,
    MAX_BATCH_SIZE,
    ManifestAdapterOptions,
    parse_manifest_adapter_options,
)
from asr_worker_transformers5.snapshot import REQUIRED_FILES_BY_ADAPTER

DEFAULT_GPU_ID = 0
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
DEFAULT_BATCH_SIZE = 8
DEFAULT_CHUNK_MAX_SECONDS = 30.0
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 9002
DEFAULT_WORKER_ID = "worker-transformers5"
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
    batch_size: int = DEFAULT_BATCH_SIZE
    chunk_max_seconds: float = DEFAULT_CHUNK_MAX_SECONDS
    adapter_options: ManifestAdapterOptions = field(
        default_factory=ManifestAdapterOptions
    )
    host: str = DEFAULT_HOST
    port: int = DEFAULT_PORT
    worker_id: str = DEFAULT_WORKER_ID
    log_level: str = DEFAULT_LOG_LEVEL

    def __post_init__(self) -> None:
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must not be blank")
        if not isinstance(self.model_path, Path):
            object.__setattr__(self, "model_path", Path(self.model_path))
        if not self.model_path.is_absolute():
            raise ValueError("model_path must be an absolute path")
        if self.adapter not in REQUIRED_FILES_BY_ADAPTER:
            known = ", ".join(sorted(REQUIRED_FILES_BY_ADAPTER))
            raise ValueError(f"adapter must be one of: {known}")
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
            not isinstance(self.batch_size, int)
            or isinstance(self.batch_size, bool)
            or not 1 <= self.batch_size <= MAX_BATCH_SIZE
        ):
            raise ValueError(
                f"batch_size must be an integer between 1 and {MAX_BATCH_SIZE}"
            )
        if (
            isinstance(self.chunk_max_seconds, bool)
            or not isinstance(self.chunk_max_seconds, (int, float))
            or not math.isfinite(float(self.chunk_max_seconds))
            or float(self.chunk_max_seconds) <= 0
        ):
            raise ValueError("chunk_max_seconds must be a positive number")
        if not isinstance(self.adapter_options, ManifestAdapterOptions):
            raise ValueError("adapter_options must be validated adapter options")
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must not be blank")
        if (
            not isinstance(self.port, int)
            or isinstance(self.port, bool)
            or not 1 <= self.port <= 65535
        ):
            raise ValueError("port must be an integer between 1 and 65535")
        if not isinstance(self.worker_id, str) or not self.worker_id.strip():
            raise ValueError("worker_id must not be blank")
        normalized_level = (
            self.log_level.upper() if isinstance(self.log_level, str) else ""
        )
        if normalized_level not in LOG_LEVELS:
            known = ", ".join(sorted(set(LOG_LEVELS.values())))
            raise ValueError(f"log_level must be one of: {known}")
        object.__setattr__(self, "log_level", LOG_LEVELS[normalized_level])


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the transformers5 ASR worker"
    )
    parser.add_argument("--model-id")
    parser.add_argument("--model-path")
    parser.add_argument("--adapter")
    parser.add_argument("--token", dest="internal_token")
    parser.add_argument("--gpu-id")
    parser.add_argument("--gpu-memory-utilization")
    parser.add_argument("--batch-size")
    parser.add_argument("--chunk-max-seconds")
    parser.add_argument("--adapter-options")
    parser.add_argument("--host")
    parser.add_argument("--port")
    parser.add_argument("--worker-id")
    parser.add_argument("--log-level")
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


def _parse_int(value: str | None, *, source: str, default: int) -> int:
    if value is None:
        return default
    try:
        return int(value.strip())
    except ValueError:
        raise WorkerConfigError(
            f"invalid {source}: expected an integer"
        ) from None


def _parse_float(value: str | None, *, source: str, default: float) -> float:
    if value is None:
        return default
    try:
        return float(value.strip())
    except ValueError:
        raise WorkerConfigError(
            f"invalid {source}: expected a number"
        ) from None


def _parse_adapter_options(
    cli_value: str | None,
    env: Mapping[str, str],
    *,
    adapter: str,
) -> ManifestAdapterOptions:
    source = (
        "--adapter-options"
        if cli_value is not None
        else "ASR_WORKER_ADAPTER_OPTIONS"
    )
    raw = (
        cli_value
        if cli_value is not None
        else env.get("ASR_WORKER_ADAPTER_OPTIONS")
    )
    payload: dict[str, Any] = {}
    if raw is not None and raw.strip():
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            raise WorkerConfigError(
                f"invalid {source}: expected a JSON object"
            ) from None
        if not isinstance(parsed, dict):
            raise WorkerConfigError(
                f"invalid {source}: expected a JSON object"
            )
        payload = parsed
    if adapter not in KNOWN_ADAPTERS:
        # WorkerConfig validation reports the unsupported adapter clearly.
        return ManifestAdapterOptions()
    try:
        return parse_manifest_adapter_options(adapter, payload)
    except InvalidAdapterOptionsError as exc:
        raise WorkerConfigError(
            f"invalid {source}: {exc.message}"
        ) from None


def parse_worker_config(
    argv: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
) -> WorkerConfig:
    """Parse worker settings from CLI overrides and ``ASR_WORKER_*`` variables."""

    args = _build_parser().parse_args(argv)
    environ = os.environ if env is None else env
    field_labels = {
        "model_id": (
            "--model-id"
            if args.model_id is not None
            else "ASR_WORKER_MODEL_ID"
        ),
        "model_path": (
            "--model-path"
            if args.model_path is not None
            else "ASR_WORKER_MODEL_PATH"
        ),
        "adapter": (
            "--adapter" if args.adapter is not None else "ASR_WORKER_ADAPTER"
        ),
        "internal_token": (
            "--token"
            if args.internal_token is not None
            else "ASR_WORKER_INTERNAL_TOKEN"
        ),
        "gpu_id": (
            "--gpu-id"
            if args.gpu_id is not None
            else "ASR_WORKER_GPU_ID"
        ),
        "gpu_memory_utilization": (
            "--gpu-memory-utilization"
            if args.gpu_memory_utilization is not None
            else "ASR_WORKER_GPU_MEMORY_UTILIZATION"
        ),
        "batch_size": (
            "--batch-size"
            if args.batch_size is not None
            else "ASR_WORKER_BATCH_SIZE"
        ),
        "chunk_max_seconds": (
            "--chunk-max-seconds"
            if args.chunk_max_seconds is not None
            else "ASR_WORKER_CHUNK_MAX_SECONDS"
        ),
        "host": "--host" if args.host is not None else "ASR_WORKER_HOST",
        "port": "--port" if args.port is not None else "ASR_WORKER_PORT",
        "worker_id": (
            "--worker-id" if args.worker_id is not None else "ASR_WORKER_ID"
        ),
        "log_level": (
            "--log-level"
            if args.log_level is not None
            else "ASR_WORKER_LOG_LEVEL"
        ),
    }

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
    manifest_options = _parse_adapter_options(
        args.adapter_options,
        environ,
        adapter=adapter or "",
    )
    batch_default = (
        manifest_options.batch_size
        if manifest_options.batch_size is not None
        else DEFAULT_BATCH_SIZE
    )
    gpu_id_raw = _value(args.gpu_id, environ, env_name="ASR_WORKER_GPU_ID")
    utilization_raw = _value(
        args.gpu_memory_utilization,
        environ,
        env_name="ASR_WORKER_GPU_MEMORY_UTILIZATION",
    )
    batch_size_raw = _value(
        args.batch_size,
        environ,
        env_name="ASR_WORKER_BATCH_SIZE",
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
    worker_id = _value(args.worker_id, environ, env_name="ASR_WORKER_ID")
    if worker_id is None:
        worker_id = DEFAULT_WORKER_ID
    log_level = _value(args.log_level, environ, env_name="ASR_WORKER_LOG_LEVEL")
    if log_level is None:
        log_level = DEFAULT_LOG_LEVEL

    field_names = (
        "model_id",
        "model_path",
        "adapter",
        "internal_token",
        "gpu_id",
        "gpu_memory_utilization",
        "batch_size",
        "chunk_max_seconds",
        "host",
        "port",
        "worker_id",
        "log_level",
    )
    try:
        worker_config = WorkerConfig(
            model_id=model_id or "",
            model_path=Path(model_path_raw or ""),
            adapter=adapter or "",
            internal_token=internal_token or "",
            gpu_id=_parse_int(
                gpu_id_raw,
                source=field_labels["gpu_id"],
                default=DEFAULT_GPU_ID,
            ),
            gpu_memory_utilization=_parse_float(
                utilization_raw,
                source=field_labels["gpu_memory_utilization"],
                default=DEFAULT_GPU_MEMORY_UTILIZATION,
            ),
            batch_size=_parse_int(
                batch_size_raw,
                source=field_labels["batch_size"],
                default=batch_default,
            ),
            chunk_max_seconds=_parse_float(
                chunk_max_raw,
                source=field_labels["chunk_max_seconds"],
                default=DEFAULT_CHUNK_MAX_SECONDS,
            ),
            adapter_options=manifest_options,
            host=host,
            port=_parse_int(
                port_raw,
                source=field_labels["port"],
                default=DEFAULT_PORT,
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
            (name for name in field_names if message.startswith(name)),
            None,
        )
        if field_name is not None:
            source = field_labels[field_name]
            raise WorkerConfigError(f"invalid {source}: {message}") from None
        raise WorkerConfigError(f"invalid worker configuration: {message}") from None


__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_CHUNK_MAX_SECONDS",
    "DEFAULT_GPU_ID",
    "DEFAULT_GPU_MEMORY_UTILIZATION",
    "DEFAULT_HOST",
    "DEFAULT_LOG_LEVEL",
    "DEFAULT_PORT",
    "DEFAULT_WORKER_ID",
    "MAX_BATCH_SIZE",
    "WorkerConfig",
    "WorkerConfigError",
    "parse_worker_config",
]
