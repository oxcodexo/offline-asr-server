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
    WorkerHealth,
    WorkerTranscribeRequest,
    WorkerTranscribeResponse,
)

WORKER_VERSION = "0.1.0"
WORKER_NAME = "fake"


class WorkerRequestError(Exception):
    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass
class FakeWorkerState:
    delay_seconds: float = 0.0
    fail_next: int = 0
    failure_status: int = 500
    failure_message: str = "fake worker injected failure"
    request_count: int = 0
    last_request: dict[str, Any] | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


class FakeWorkerControl(BaseModel):
    model_config = ConfigDict(extra="forbid")

    delay_seconds: float | None = Field(default=None, ge=0)
    fail_next: int | None = Field(default=None, ge=0)
    failure_status: int | None = Field(default=None, ge=400, le=599)
    failure_message: str | None = None


def _check_chunk(chunk: WorkerChunk) -> None:
    path = Path(chunk.path)
    if not path.is_file():
        raise WorkerRequestError(f"chunk file does not exist: {chunk.id}")
    if chunk.end <= chunk.start:
        raise WorkerRequestError(f"chunk end must be after start: {chunk.id}")
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getframerate() != 16_000:
                raise WorkerRequestError(
                    f"chunk {chunk.id} must be 16 kHz, got {wav.getframerate()} Hz"
                )
            if wav.getnchannels() != 1:
                raise WorkerRequestError(
                    f"chunk {chunk.id} must be mono, got {wav.getnchannels()} channels"
                )
            duration = wav.getnframes() / wav.getframerate()
    except (wave.Error, EOFError) as exc:
        raise WorkerRequestError(f"chunk {chunk.id} is not a valid WAV file") from exc
    if chunk.end > duration + 0.05:
        raise WorkerRequestError(
            f"chunk {chunk.id} ends at {chunk.end:.3f}s beyond file duration {duration:.3f}s"
        )


def _validate_request(body: WorkerTranscribeRequest) -> None:
    previous_end = 0.0
    seen: set[str] = set()
    for chunk in body.chunks:
        if chunk.id in seen:
            raise WorkerRequestError(f"duplicate chunk id: {chunk.id}")
        seen.add(chunk.id)
        if chunk.start < previous_end - 0.001:
            raise WorkerRequestError("chunks must be ordered and non-overlapping")
        previous_end = chunk.end
        _check_chunk(chunk)


def create_fake_worker_app(internal_token: str) -> FastAPI:
    if not internal_token:
        raise ValueError("internal_token must not be empty")

    state = FakeWorkerState()
    app = FastAPI(title="ASR fake worker", version=WORKER_VERSION)
    app.state.fake_worker = state

    def require_token(request: Request) -> None:
        header = request.headers.get("authorization", "")
        scheme, _, value = header.partition(" ")
        if scheme.lower() != "bearer" or not hmac.compare_digest(
            value.strip(), internal_token
        ):
            raise WorkerRequestError("invalid or missing internal token", status_code=401)

    @app.exception_handler(WorkerRequestError)
    async def worker_error_handler(
        _request: Request, exc: WorkerRequestError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": exc.message,
                    "type": "worker_error",
                    "code": "invalid_request" if exc.status_code < 500 else "worker_failure",
                }
            },
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        _request: Request, _exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "error": {
                    "message": "invalid transcription request shape",
                    "type": "worker_error",
                    "code": "invalid_request",
                }
            },
        )

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        _request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "message": str(exc.detail),
                    "type": "worker_error",
                    "code": "not_found" if exc.status_code == 404 else "http_error",
                }
            },
        )

    @app.get("/health", response_model=WorkerHealth, dependencies=[Depends(require_token)])
    async def health() -> WorkerHealth:
        return WorkerHealth(status="ok", version=WORKER_VERSION)

    @app.get(
        "/capabilities",
        response_model=WorkerCapabilities,
        dependencies=[Depends(require_token)],
    )
    async def capabilities() -> WorkerCapabilities:
        return WorkerCapabilities(
            worker=WORKER_NAME,
            version=WORKER_VERSION,
            adapters=["fake"],
            supports_segments=True,
            supports_language=True,
        )

    @app.post(
        "/transcribe",
        response_model=WorkerTranscribeResponse,
        dependencies=[Depends(require_token)],
    )
    async def transcribe(body: WorkerTranscribeRequest) -> WorkerTranscribeResponse:
        _validate_request(body)
        async with state.lock:
            if state.delay_seconds:
                await asyncio.sleep(state.delay_seconds)
            if state.fail_next > 0:
                state.fail_next -= 1
                raise WorkerRequestError(
                    state.failure_message, status_code=state.failure_status
                )
            state.request_count += 1
            state.last_request = body.model_dump(mode="json")

        language = body.options.language or "en"
        return WorkerTranscribeResponse(
            request_id=body.request_id,
            model_id=body.model.id,
            language=language,
            chunks=[
                WorkerChunkResult(
                    id=chunk.id,
                    text=(
                        f"fake worker transcribed {chunk.id} "
                        f"from {chunk.start:.2f}s to {chunk.end:.2f}s"
                    ),
                    language=language,
                )
                for chunk in body.chunks
            ],
        )

    @app.post("/_control", dependencies=[Depends(require_token)])
    async def control(body: FakeWorkerControl) -> dict[str, Any]:
        async with state.lock:
            if body.delay_seconds is not None:
                state.delay_seconds = body.delay_seconds
            if body.fail_next is not None:
                state.fail_next = body.fail_next
            if body.failure_status is not None:
                state.failure_status = body.failure_status
            if body.failure_message is not None:
                state.failure_message = body.failure_message
        return _state_snapshot(state)

    @app.delete("/_control", dependencies=[Depends(require_token)])
    async def reset_control() -> dict[str, Any]:
        async with state.lock:
            state.delay_seconds = 0.0
            state.fail_next = 0
            state.failure_status = 500
            state.failure_message = "fake worker injected failure"
            state.request_count = 0
            state.last_request = None
        return _state_snapshot(state)

    @app.get("/_control", dependencies=[Depends(require_token)])
    async def read_control() -> dict[str, Any]:
        async with state.lock:
            return _state_snapshot(state)

    @app.get("/_control/last-request", dependencies=[Depends(require_token)])
    async def last_request() -> dict[str, Any]:
        async with state.lock:
            return {"last_request": state.last_request}

    return app


def _state_snapshot(state: FakeWorkerState) -> dict[str, Any]:
    return {
        "delay_seconds": state.delay_seconds,
        "fail_next": state.fail_next,
        "failure_status": state.failure_status,
        "failure_message": state.failure_message,
        "request_count": state.request_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the deterministic fake ASR worker")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9001)
    parser.add_argument("--token", required=True)
    args = parser.parse_args()
    uvicorn.run(
        create_fake_worker_app(args.token),
        host=args.host,
        port=args.port,
        log_level="warning",
    )


if __name__ == "__main__":
    main()
