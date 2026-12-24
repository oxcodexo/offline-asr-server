"""Command-line entrypoint for the vLLM Voxtral worker."""

from __future__ import annotations

import logging
import sys

import uvicorn

from asr_worker_vllm.app import COMPONENT, create_worker_app
from asr_worker_vllm.config import WorkerConfigError, parse_worker_config
from asr_worker_vllm.errors import WorkerError
from asr_worker_vllm.logging_setup import configure_logging
from asr_worker_vllm.processes import run_child_processes
from asr_worker_vllm.runtime import configure_offline_environment
from asr_worker_vllm.snapshot import validate_snapshot

logger = logging.getLogger("asr_worker_vllm.startup")


def run_worker_server(argv: list[str]) -> int:
    """Run only the worker HTTP API process (spawned by the entrypoint)."""

    configure_offline_environment()
    configure_logging()
    try:
        config = parse_worker_config(argv)
    except WorkerConfigError as exc:
        logger.error(
            "worker configuration invalid",
            extra={
                "event": "configuration.invalid",
                "component": COMPONENT,
                "error": str(exc),
            },
        )
        return 2

    configure_logging(getattr(logging, config.log_level))
    try:
        app = create_worker_app(config)
    except WorkerError as exc:
        logger.error(
            "worker startup aborted",
            extra={
                "event": "worker.startup.failed",
                "component": COMPONENT,
                "worker_id": config.worker_id,
                "model_id": config.model_id,
                "adapter": config.adapter,
                "error_code": exc.code,
                "error_type": exc.error_type,
                "error": str(exc),
            },
        )
        return 1

    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_config=None,
        access_log=False,
    )
    return 0


def run_entrypoint(argv: list[str]) -> int:
    """Validate config/snapshot, then launch vLLM and the worker API."""

    configure_offline_environment()
    configure_logging()
    try:
        config = parse_worker_config(argv)
    except WorkerConfigError as exc:
        logger.error(
            "worker configuration invalid",
            extra={
                "event": "configuration.invalid",
                "component": COMPONENT,
                "error": str(exc),
            },
        )
        return 2

    configure_logging(getattr(logging, config.log_level))
    try:
        snapshot = validate_snapshot(config.model_path, adapter=config.adapter)
    except WorkerError as exc:
        logger.error(
            "worker startup snapshot validation failed",
            extra={
                "event": "worker.startup.invalid_snapshot",
                "component": COMPONENT,
                "worker_id": config.worker_id,
                "model_id": config.model_id,
                "adapter": config.adapter,
                "error_code": exc.code,
                "error_type": exc.error_type,
                "error": str(exc),
            },
        )
        return 1

    logger.info(
        "worker entrypoint starting internal vLLM and worker API",
        extra={
            "event": "worker.entrypoint.starting",
            "component": COMPONENT,
            "worker_id": config.worker_id,
            "model_id": config.model_id,
            "adapter": config.adapter,
            "gpu_id": config.gpu_id,
        },
    )
    exit_code = run_child_processes(config, snapshot)
    if exit_code != 0:
        logger.error(
            "worker entrypoint exiting after child failure",
            extra={
                "event": "worker.entrypoint.failed",
                "component": COMPONENT,
                "worker_id": config.worker_id,
                "model_id": config.model_id,
                "adapter": config.adapter,
                "exit_code": exit_code,
            },
        )
    return exit_code


def main(argv: list[str] | None = None) -> int:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if arguments and arguments[0] == "serve":
        return run_worker_server(arguments[1:])
    return run_entrypoint(arguments)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
