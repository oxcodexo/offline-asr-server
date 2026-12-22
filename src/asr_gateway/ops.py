"""Separate ops listener exposing liveness and readiness probes."""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import JSONResponse

from asr_gateway.config import Settings
from asr_gateway.worker_router import WorkerRouter


def create_ops_app(settings: Settings, worker_router: WorkerRouter) -> FastAPI:
    app = FastAPI(
        title="ASR Gateway Ops",
        version="0.1.0",
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.settings = settings
    app.state.worker_router = worker_router

    @app.get("/healthz")
    async def healthz() -> JSONResponse:
        return JSONResponse(status_code=200, content={"status": "ok"})

    @app.get("/readyz")
    async def readyz() -> JSONResponse:
        state_ok = _state_directory_ready(settings.state_directory)
        control_plane = await worker_router.control_plane_readiness()
        checks = {
            "state": "ok" if state_ok else "unavailable",
            "manifest": "ok",
            "control_plane": control_plane.detail,
        }
        if state_ok and control_plane.ready:
            return JSONResponse(
                status_code=200,
                content={"status": "ok", "checks": checks},
            )
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "checks": checks},
        )

    return app


def _state_directory_ready(directory: Path) -> bool:
    return directory.is_dir() and os.access(directory, os.R_OK | os.W_OK | os.X_OK)


__all__ = ["create_ops_app"]
