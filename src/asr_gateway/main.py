"""Command-line entry point for the gateway."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import uvicorn

from asr_gateway.app import create_app
from asr_gateway.config import ConfigError
from asr_gateway.logging_setup import configure_logging

logger = logging.getLogger("asr_gateway.startup")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the ASR gateway")
    parser.add_argument("--config", required=True, type=Path, help="gateway TOML configuration")
    parser.add_argument("--secrets", required=True, type=Path, help="secret TOML configuration")
    args = parser.parse_args(argv)

    configure_logging()
    try:
        app = create_app(args.config, args.secrets)
    except ConfigError as exc:
        logger.error(
            "configuration.invalid",
            extra={"event": "configuration.invalid", "error": str(exc)},
        )
        raise SystemExit(2) from None

    settings = app.state.settings
    uvicorn.run(
        app,
        host=settings.gateway.server.host,
        port=settings.gateway.server.port,
        log_config=None,
        access_log=False,
    )


if __name__ == "__main__":
    main()
