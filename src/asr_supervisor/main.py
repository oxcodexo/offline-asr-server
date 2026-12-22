"""Command-line entry point for the supervisor."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import uvicorn

from asr_supervisor.app import COMPONENT, create_supervisor_app
from asr_supervisor.config import ConfigError, load_supervisor_config
from asr_supervisor.logging_setup import configure_logging

logger = logging.getLogger("asr_supervisor.startup")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the ASR supervisor")
    parser.add_argument("--config", required=True, type=Path, help="supervisor TOML configuration")
    parser.add_argument(
        "--secrets", required=True, type=Path, help="shared secret TOML configuration"
    )
    args = parser.parse_args(argv)

    configure_logging()
    try:
        config = load_supervisor_config(args.config, args.secrets)
    except ConfigError as exc:
        logger.error(
            "configuration.invalid",
            extra={
                "event": "configuration.invalid",
                "component": COMPONENT,
                "error": str(exc),
            },
        )
        raise SystemExit(2) from None

    app = create_supervisor_app(config)
    uvicorn.run(
        app,
        host=config.settings.server.host,
        port=config.settings.server.port,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
