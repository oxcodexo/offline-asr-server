"""Command-line entry point for the gateway."""

from __future__ import annotations

import argparse
import ipaddress
import logging
import threading
import time
from pathlib import Path

import uvicorn

from asr_gateway.app import create_app_from_settings
from asr_gateway.config import ConfigError, Settings, load_settings
from asr_gateway.logging_setup import configure_logging
from asr_gateway.ops import create_ops_app

logger = logging.getLogger("asr_gateway.startup")
OPS_START_TIMEOUT_SECONDS = 5.0


def _is_loopback_host(host: str) -> bool:
    normalized = host.strip().lower()
    if normalized == "localhost":
        return True
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    try:
        return ipaddress.ip_address(normalized).is_loopback
    except ValueError:
        return False


def warn_if_insecure_admin_transport(settings: Settings) -> None:
    """Log a warning when the admin UI/API is exposed over non-loopback HTTP."""

    if not settings.admin_configured or settings.gateway.admin.cookie_secure:
        return
    host = settings.gateway.server.host
    if _is_loopback_host(host):
        return
    logger.warning(
        "admin UI/API is served over plain HTTP on a non-loopback address; "
        "terminate TLS at a reverse proxy with [admin] cookie_secure = true "
        "or use an SSH tunnel, and do not expose /admin or /v1/admin on "
        "untrusted networks",
        extra={"event": "admin.insecure_transport", "host": host},
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run the ASR gateway")
    parser.add_argument("--config", required=True, type=Path, help="gateway TOML configuration")
    parser.add_argument("--secrets", required=True, type=Path, help="secret TOML configuration")
    parser.add_argument(
        "--ops-host",
        default=None,
        help="override the ops listener host from configuration",
    )
    parser.add_argument(
        "--ops-port",
        default=None,
        type=int,
        help="override the ops listener port from configuration",
    )
    args = parser.parse_args(argv)

    configure_logging()
    try:
        settings = load_settings(args.config, args.secrets)
        if args.ops_host is not None:
            settings.gateway.ops.host = args.ops_host
        if args.ops_port is not None:
            settings.gateway.ops.port = args.ops_port
    except ConfigError as exc:
        logger.error(
            "configuration.invalid",
            extra={"event": "configuration.invalid", "error": str(exc)},
        )
        raise SystemExit(2) from None

    warn_if_insecure_admin_transport(settings)
    app = create_app_from_settings(settings)
    ops_app = create_ops_app(settings, app.state.worker_router)
    ops_server = uvicorn.Server(
        uvicorn.Config(
            ops_app,
            host=settings.gateway.ops.host,
            port=settings.gateway.ops.port,
            log_config=None,
            access_log=False,
        )
    )
    ops_thread = threading.Thread(target=ops_server.run, name="asr-gateway-ops", daemon=True)
    ops_thread.start()
    deadline = time.monotonic() + OPS_START_TIMEOUT_SECONDS
    while not ops_server.started and ops_thread.is_alive() and time.monotonic() < deadline:
        time.sleep(0.01)
    if not ops_server.started:
        logger.error(
            "ops.listener.failed",
            extra={
                "event": "ops.listener.failed",
                "host": settings.gateway.ops.host,
                "port": settings.gateway.ops.port,
            },
        )
        ops_server.should_exit = True
        ops_thread.join(timeout=OPS_START_TIMEOUT_SECONDS)
        raise SystemExit(1)

    try:
        uvicorn.run(
            app,
            host=settings.gateway.server.host,
            port=settings.gateway.server.port,
            log_config=None,
            access_log=False,
        )
    finally:
        ops_server.should_exit = True
        ops_thread.join(timeout=OPS_START_TIMEOUT_SECONDS)


if __name__ == "__main__":
    main()
