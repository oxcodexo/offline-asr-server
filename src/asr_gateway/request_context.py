"""Typed accessors for request-scoped gateway state."""

from __future__ import annotations

from typing import cast

from fastapi import Request

from asr_gateway.config import Settings
from asr_gateway.job_manager import JobManager
from asr_gateway.job_store import JobStore
from asr_gateway.manifest import ModelRegistry
from asr_gateway.metrics import Metrics
from asr_gateway.observability import RecentErrorStore
from asr_gateway.rate_limit import RateLimiter
from asr_gateway.scheduler import SchedulerRegistry
from asr_gateway.vad import VoiceActivityDetector
from asr_gateway.worker_client import WorkerClient
from asr_gateway.worker_router import WorkerRouter


def get_worker_router(request: Request) -> WorkerRouter:
    return cast(WorkerRouter, request.app.state.worker_router)


def get_settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def get_registry(request: Request) -> ModelRegistry:
    return cast(ModelRegistry, request.app.state.registry)


def get_worker_client(request: Request) -> WorkerClient:
    return cast(WorkerClient, request.app.state.worker_client)


def get_vad_detector(request: Request) -> VoiceActivityDetector:
    return cast(VoiceActivityDetector, request.app.state.vad_detector)


def get_rate_limiter(request: Request) -> RateLimiter:
    return cast(RateLimiter, request.app.state.rate_limiter)


def get_request_id(request: Request) -> str:
    return cast(str, request.state.request_id)


def get_job_store(request: Request) -> JobStore:
    return cast(JobStore, request.app.state.job_store)


def get_job_manager(request: Request) -> JobManager:
    return cast(JobManager, request.app.state.job_manager)


def get_schedulers(request: Request) -> SchedulerRegistry:
    return cast(SchedulerRegistry, request.app.state.schedulers)


def get_metrics(request: Request) -> Metrics | None:
    return cast(Metrics | None, getattr(request.app.state, "metrics", None))


def get_recent_errors(request: Request) -> RecentErrorStore | None:
    return cast(
        RecentErrorStore | None,
        getattr(request.app.state, "recent_errors", None),
    )


def request_log_extra(request: Request, event: str) -> dict[str, object]:
    return {
        "event": event,
        "request_id": get_request_id(request),
        "method": request.method,
        "path": request.url.path,
    }
