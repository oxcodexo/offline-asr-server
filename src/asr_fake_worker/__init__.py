"""Deterministic fake worker used by the default test harness.

The fake worker implements the real internal worker HTTP contract. It validates
the request shape, checks that every chunk is a 16 kHz mono WAV, and returns
deterministic per-chunk text. It can inject delays and failures through its
control endpoints so the gateway's error paths are testable without a GPU.
"""

from __future__ import annotations

import argparse
import asyncio
import hmac
import logging
import os
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from starlette.exceptions import HTTPException as StarletteHTTPException

from asr_contracts import (
    WorkerCapabilities,
    WorkerChunk,
    WorkerChunkResult,
    WorkerErrorDetail,
    WorkerErrorEnvelope,
    WorkerHealth,
    WorkerTranscribeRequest,
    WorkerTranscribeResponse,
)
from asr_contracts.http import (
    CAPABILITY_PROBE_HEADER,
    CAPABILITY_PROBE_VALUE,
    http_error_code,
    parse_bearer_token,
    resolve_request_id,
    validate_request_id,
)
from asr_fake_worker.logging_setup import configure_logging
from asr_gateway.capabilities import default_capabilities, normalize_capabilities
from asr_gateway.languages import canonicalize_languages
from asr_logging import register_secret

WORKER_VERSION = "0.1.0"
WORKER_NAME = "fake"
COMPONENT = "worker-fake"
DEFAULT_DELAY_SECONDS = 0.0
DEFAULT_FAILURE_STATUS = 500
DEFAULT_FAILURE_MESSAGE = "fake worker injected failure"

logger = logging.getLogger("asr_fake_worker")


class WorkerHttpError(Exception):
    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


class FakeWorkerControl(BaseModel):
    model_config = ConfigDict(extra="forbid")

    delay_seconds: float | None = Field(default=None, ge=0)
    fail_next: int | None = Field(default=None, ge=0)
    failure_status: int | None = Field(default=None, ge=400, le=599)
    failure_message: str | None = None
    empty_text: bool | None = None
    empty_text_indices: list[int] | None = None
    health_failing: bool | None = None
    health_fail_count: int | None = Field(default=None, ge=0)
    block_all: bool | None = None
    capabilities: dict[str, Any] | None = None
    languages: list[str] | None = None


class FakeWorkerRelease(BaseModel):
    model_config = ConfigDict(extra="forbid")

    count: int | None = Field(default=None, ge=0)


@dataclass(eq=False)
class PendingBlock:
    request_id: str
    event: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class FakeWorkerState:
    delay_seconds: float = DEFAULT_DELAY_SECONDS
    fail_next: int = 0
    failure_status: int = DEFAULT_FAILURE_STATUS
    failure_message: str = DEFAULT_FAILURE_MESSAGE
    empty_text: bool = False
    empty_text_indices: list[int] = field(default_factory=list)
    health_failing: bool = False
    health_fail_count: int = 0
    block_all: bool = False
    capabilities: dict[str, Any] = field(default_factory=default_capabilities)
    languages: list[str] = field(default_factory=list)
    request_count: int = 0
    started_count: int = 0
    in_flight: int = 0
    max_in_flight: int = 0
    last_request: dict[str, Any] | None = None
    request_order: list[dict[str, Any]] = field(default_factory=list)
    pending_blocks: list[PendingBlock] = field(default_factory=list)
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)

    def reset(self) -> None:
        for pending in self.pending_blocks:
            pending.event.set()
        self.pending_blocks.clear()
        self.delay_seconds = DEFAULT_DELAY_SECONDS
        self.fail_next = 0
        self.failure_status = DEFAULT_FAILURE_STATUS
        self.failure_message = DEFAULT_FAILURE_MESSAGE
        self.empty_text = False
        self.empty_text_indices = []
        self.health_failing = False
        self.health_fail_count = 0
        self.block_all = False
        self.capabilities = default_capabilities()
        self.languages = []
        self.request_count = 0
        self.started_count = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self.last_request = None
        self.request_order = []

    def apply(self, control: FakeWorkerControl) -> None:
        if control.delay_seconds is not None:
            self.delay_seconds = control.delay_seconds
        if control.fail_next is not None:
            self.fail_next = control.fail_next
        if control.failure_status is not None:
            self.failure_status = control.failure_status
        if control.failure_message is not None:
            self.failure_message = control.failure_message
        if control.empty_text is not None:
            self.empty_text = control.empty_text
        if control.empty_text_indices is not None:
            self.empty_text_indices = list(control.empty_text_indices)
        if control.health_failing is not None:
            self.health_failing = control.health_failing
        if control.health_fail_count is not None:
            self.health_fail_count = control.health_fail_count
        if control.block_all is not None:
            self.block_all = control.block_all
        if control.capabilities is not None:
            try:
                normalized = normalize_capabilities(control.capabilities)
            except ValueError as exc:
                raise WorkerHttpError(
                    f"invalid capabilities: {exc}", status_code=422
                ) from None
            self.capabilities = normalized
        if control.languages is not None:
            try:
                self.languages = canonicalize_languages(control.languages)
            except ValueError as exc:
                raise WorkerHttpError(
                    f"invalid languages: {exc}", status_code=422
                ) from None

    def release(self, count: int | None) -> int:
        if count is None:
            released = list(self.pending_blocks)
            self.pending_blocks.clear()
        else:
            released = self.pending_blocks[:count]
            del self.pending_blocks[:count]
        for pending in released:
            pending.event.set()
        return len(released)

    def snapshot(self) -> dict[str, Any]:
        return {
            "delay_seconds": self.delay_seconds,
            "fail_next": self.fail_next,
            "failure_status": self.failure_status,
            "failure_message": self.failure_message,
            "empty_text": self.empty_text,
            "empty_text_indices": list(self.empty_text_indices),
            "health_failing": self.health_failing,
            "health_fail_count": self.health_fail_count,
            "block_all": self.block_all,
            "capabilities": dict(self.capabilities),
            "languages": list(self.languages),
            "request_count": self.request_count,
            "started_count": self.started_count,
            "in_flight": self.in_flight,
            "max_in_flight": self.max_in_flight,
            "blocked_count": len(self.pending_blocks),
            "request_order": [dict(entry) for entry in self.request_order],
        }


def _worker_error_response(
    status_code: int, message: str, *, code: str
) -> JSONResponse:
    envelope = WorkerErrorEnvelope(
        error=WorkerErrorDetail(
            message=message,
            type="worker_error",
            code=code,
            retryable=status_code >= 500,
        )
    )
    return JSONResponse(status_code=status_code, content=envelope.model_dump())


def _check_chunk(chunk: WorkerChunk) -> None:
    path = Path(chunk.path)
    if not path.is_file():
        raise WorkerHttpError(f"chunk file does not exist: {chunk.id}")
    if chunk.end <= chunk.start:
        raise WorkerHttpError(f"chunk end must be after start: {chunk.id}")
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getframerate() != 16_000:
                raise WorkerHttpError(
                    f"chunk {chunk.id} must be 16 kHz, got {wav.getframerate()} Hz"
                )
            if wav.getnchannels() != 1:
                raise WorkerHttpError(
                    f"chunk {chunk.id} must be mono, got {wav.getnchannels()} channels"
                )
            duration = wav.getnframes() / wav.getframerate()
    except (wave.Error, EOFError) as exc:
        raise WorkerHttpError(f"chunk {chunk.id} is not a valid WAV file") from exc
    if abs(duration - (chunk.end - chunk.start)) > 0.05:
        raise WorkerHttpError(
            f"chunk {chunk.id} spans {chunk.start:.3f}s to {chunk.end:.3f}s "
            f"but file duration is {duration:.3f}s"
        )


def _validate_request(body: WorkerTranscribeRequest) -> None:
    previous_end = 0.0
    seen: set[str] = set()
    for chunk in body.chunks:
        if chunk.id in seen:
            raise WorkerHttpError(f"duplicate chunk id: {chunk.id}")
        seen.add(chunk.id)
        if chunk.start < previous_end - 0.001:
            raise WorkerHttpError("chunks must be ordered and non-overlapping")
        previous_end = chunk.end
        _check_chunk(chunk)


def create_fake_worker_app(
    internal_token: str, *, worker_id: str | None = None
) -> FastAPI:
    if not internal_token:
        raise ValueError("internal_token must not be empty")
    register_secret(internal_token)
    resolved_worker_id = worker_id or os.environ.get("ASR_WORKER_ID") or "worker-fake"

    state = FakeWorkerState()
    app = FastAPI(
        title="ASR fake worker",
        version=WORKER_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
    )
    app.state.fake_worker = state

    def require_token(request: Request) -> None:
        token = parse_bearer_token(request.headers.get("authorization"))
        if token is None or not hmac.compare_digest(
            token.encode("utf-8"), internal_token.encode("utf-8")
        ):
            raise WorkerHttpError("invalid or missing internal token", status_code=401)

    @app.exception_handler(WorkerHttpError)
    async def worker_error_handler(
        request: Request, exc: WorkerHttpError
    ) -> JSONResponse:
        code = "invalid_request" if exc.status_code < 500 else "worker_failure"
        request.state.error_code = code
        return _worker_error_response(exc.status_code, exc.message, code=code)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        request.state.error_code = "invalid_request"
        return _worker_error_response(
            422, "invalid transcription request shape", code="invalid_request"
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        code = http_error_code(exc.status_code)
        request.state.error_code = code
        return _worker_error_response(exc.status_code, str(exc.detail), code=code)

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next: Any) -> Any:
        started = time.perf_counter()
        request.state.request_id = resolve_request_id(
            request.headers.get("x-request-id")
        )
        if request.headers.get(CAPABILITY_PROBE_HEADER) == CAPABILITY_PROBE_VALUE:
            return await call_next(request)
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            logger.error(
                "worker request failed",
                extra={
                    "event": "request.failed",
                    "component": COMPONENT,
                    "worker_id": resolved_worker_id,
                    "model_id": getattr(request.state, "model_id", None),
                    "request_id": getattr(request.state, "request_id", None),
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": 500,
                    "duration_ms": duration_ms,
                    "error_code": "worker_failure",
                },
            )
            raise
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        status_code = int(response.status_code)
        request_id = getattr(request.state, "request_id", None)
        response.headers["X-Request-ID"] = request_id or ""
        event = "request.completed" if status_code < 400 else "request.failed"
        extra: dict[str, Any] = {
            "event": event,
            "component": COMPONENT,
            "worker_id": resolved_worker_id,
            "model_id": getattr(request.state, "model_id", None),
            "request_id": request_id,
            "method": request.method,
            "path": request.url.path,
            "status_code": status_code,
            "duration_ms": duration_ms,
            "error_code": getattr(request.state, "error_code", None),
        }
        log_level = (
            logging.ERROR
            if status_code >= 500
            else logging.WARNING
            if status_code >= 400
            else logging.INFO
        )
        logger.log(
            log_level,
            "worker request completed"
            if status_code < 400
            else "worker request failed",
            extra=extra,
        )
        return response

    @app.get(
        "/health", response_model=WorkerHealth, dependencies=[Depends(require_token)]
    )
    async def health() -> WorkerHealth:
        async with state.lock:
            failing = state.health_failing
            if state.health_fail_count > 0:
                state.health_fail_count -= 1
                failing = True
        if failing:
            raise WorkerHttpError("fake worker is unhealthy", status_code=503)
        return WorkerHealth(status="ok", version=WORKER_VERSION)

    @app.get(
        "/capabilities",
        response_model=WorkerCapabilities,
        dependencies=[Depends(require_token)],
    )
    async def capabilities() -> WorkerCapabilities:
        async with state.lock:
            capability_map = dict(state.capabilities)
            languages = list(state.languages)
        return WorkerCapabilities(
            worker=WORKER_NAME,
            version=WORKER_VERSION,
            adapters=["fake"],
            supports_segments=bool(capability_map["segments"]),
            supports_language=True,
            capabilities=capability_map,
            languages=languages,
        )

    @app.post(
        "/transcribe",
        response_model=WorkerTranscribeResponse,
        dependencies=[Depends(require_token)],
    )
    async def transcribe(
        body: WorkerTranscribeRequest, request: Request
    ) -> WorkerTranscribeResponse:
        request.state.request_id = validate_request_id(body.request_id) or getattr(
            request.state, "request_id", resolve_request_id(None)
        )
        request.state.model_id = body.model.id
        _validate_request(body)
        blocked: PendingBlock | None = None
        async with state.lock:
            state.started_count += 1
            state.in_flight += 1
            state.max_in_flight = max(state.max_in_flight, state.in_flight)
            state.request_order.append(
                {
                    "sequence": len(state.request_order),
                    "request_id": body.request_id,
                    "chunk_ids": [chunk.id for chunk in body.chunks],
                }
            )
            if state.block_all:
                blocked = PendingBlock(request_id=body.request_id)
                state.pending_blocks.append(blocked)
            delay_seconds = state.delay_seconds
        try:
            if blocked is not None:
                await blocked.event.wait()
            if delay_seconds:
                await asyncio.sleep(delay_seconds)
            async with state.lock:
                if state.fail_next > 0:
                    state.fail_next -= 1
                    raise WorkerHttpError(
                        state.failure_message, status_code=state.failure_status
                    )
                state.request_count += 1
                state.last_request = body.model_dump(mode="json")
                empty_text = state.empty_text
                empty_text_indices = set(state.empty_text_indices)
        finally:
            async with state.lock:
                if blocked is not None and blocked in state.pending_blocks:
                    state.pending_blocks.remove(blocked)
                state.in_flight -= 1

        language = body.options.language or "en"
        return WorkerTranscribeResponse(
            request_id=body.request_id,
            model_id=body.model.id,
            language=language,
            chunks=[
                WorkerChunkResult(
                    id=chunk.id,
                    text=(
                        ""
                        if empty_text or index in empty_text_indices
                        else f"fake worker transcribed {chunk.id} "
                        f"from {chunk.start:.2f}s to {chunk.end:.2f}s"
                    ),
                    language=language,
                )
                for index, chunk in enumerate(body.chunks)
            ],
        )

    @app.post("/_control", dependencies=[Depends(require_token)])
    async def control(body: FakeWorkerControl) -> dict[str, Any]:
        async with state.lock:
            state.apply(body)
            return state.snapshot()

    @app.delete("/_control", dependencies=[Depends(require_token)])
    async def reset_control() -> dict[str, Any]:
        async with state.lock:
            state.reset()
            return state.snapshot()

    @app.post("/_control/release", dependencies=[Depends(require_token)])
    async def release_blocks(body: FakeWorkerRelease) -> dict[str, Any]:
        async with state.lock:
            released = state.release(body.count)
            snapshot = state.snapshot()
        snapshot["released"] = released
        return snapshot

    @app.get("/_control", dependencies=[Depends(require_token)])
    async def read_control() -> dict[str, Any]:
        async with state.lock:
            return state.snapshot()

    @app.get("/_control/last-request", dependencies=[Depends(require_token)])
    async def last_request() -> dict[str, Any]:
        async with state.lock:
            return {"last_request": state.last_request}

    logger.info(
        "worker startup ready",
        extra={
            "event": "worker.startup.ready",
            "component": COMPONENT,
            "worker_id": resolved_worker_id,
            "adapter": WORKER_NAME,
            "version": WORKER_VERSION,
        },
    )

    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the deterministic fake ASR worker"
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--token", required=True)
    parser.add_argument("--worker-id", default=None)
    args = parser.parse_args()
    configure_logging()
    uvicorn.run(
        create_fake_worker_app(args.token, worker_id=args.worker_id),
        host=args.host,
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
