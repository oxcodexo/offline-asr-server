"""Command-line entry point for the transformers5 ASR worker."""

from __future__ import annotations

import logging
import sys

import uvicorn

from asr_worker_transformers5.app import COMPONENT, create_worker_app
from asr_worker_transformers5.config import WorkerConfigError, parse_worker_config
from asr_worker_transformers5.errors import WorkerError
from asr_worker_transformers5.logging_setup import configure_logging
from asr_worker_transformers5.runtime import configure_offline_environment

logger = logging.getLogger("asr_worker_transformers5.startup")


def main(argv: list[str] | None = None) -> None:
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
        raise SystemExit(2) from None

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
        raise SystemExit(1) from None

    uvicorn.run(
        app,
        host=config.host,
        port=config.port,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
