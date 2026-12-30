"""HTTP worker service for the vLLM-backed Voxtral adapter."""

from __future__ import annotations

import asyncio
import hmac
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from asr_contracts import (
    WorkerCapabilities,
    WorkerChunk,
    WorkerChunkResult,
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
from asr_gateway.capabilities import default_capabilities
from asr_logging import register_secret
from asr_worker_vllm.adapters import VoxtralVllmAdapter
from asr_worker_vllm.audio import validate_chunk_audio
from asr_worker_vllm.config import WorkerConfig
from asr_worker_vllm.errors import (
    InvalidRequestError,
    ModelMismatchError,
    RuntimeFailureError,
    SnapshotValidationError,
    WorkerError,
    WorkerStartupError,
    WorkerUnhealthyError,
)
from asr_worker_vllm.parsing import parse_adapter_options
from asr_worker_vllm.runtime import (
    HttpVllmClient,
    VllmRuntime,
    VllmRuntimeLike,
    configure_offline_environment,
)
from asr_worker_vllm.snapshot import validate_snapshot

WORKER_NAME = "vllm"
WORKER_VERSION = "0.1.0"
COMPONENT = "worker-vllm"

logger = logging.getLogger("asr_worker_vllm")


def _error_response(exc: WorkerError) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content=exc.envelope())


def _unauthorized_error() -> WorkerError:
    return WorkerError(
        "invalid or missing internal token",
        status_code=401,
        code="unauthorized",
        retryable=False,
    )


def _validate_chunks(chunks: list[WorkerChunk]) -> None:
    seen: set[str] = set()
    previous_end = 0.0
    for chunk in chunks:
        if chunk.id in seen:
            raise InvalidRequestError(f"duplicate chunk id: {chunk.id}")
        seen.add(chunk.id)
        if chunk.end <= chunk.start:
            raise InvalidRequestError(f"chunk end must be after start: {chunk.id}")
        if chunk.start < previous_end - 0.001:
            raise InvalidRequestError("chunks must be ordered and non-overlapping")
        previous_end = chunk.end


def create_worker_app(
    config: WorkerConfig,
    *,
    runtime: VllmRuntimeLike | None = None,
) -> FastAPI:
    """Validate the snapshot, wait for internal vLLM readiness, build the app."""

    register_secret(config.internal_token)
    configure_offline_environment()

    try:
        snapshot = validate_snapshot(config.model_path, adapter=config.adapter)
    except SnapshotValidationError as exc:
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
        raise

    created_runtime = runtime is None
    worker_runtime: VllmRuntimeLike
    if runtime is not None:
        worker_runtime = runtime
    else:
        client = HttpVllmClient(
            base_url=config.vllm_base_url,
            model_name=config.model_id,
            timeout=config.vllm_request_timeout_seconds,
        )
        worker_runtime = VllmRuntime(client)

    def close_created_runtime() -> None:
        if not created_runtime:
            return
        try:
            worker_runtime.close()
        except Exception as close_exc:
            logger.warning(
                "worker startup runtime cleanup failed",
                extra={
                    "event": "worker.startup.runtime_close_failed",
                    "component": COMPONENT,
                    "worker_id": config.worker_id,
                    "model_id": config.model_id,
                    "adapter": config.adapter,
                    "error": str(close_exc),
                },
            )

    logger.info(
        "worker waiting for internal vLLM readiness",
        extra={
            "event": "worker.startup.waiting",
            "component": COMPONENT,
            "worker_id": config.worker_id,
            "model_id": config.model_id,
            "adapter": config.adapter,
            "gpu_id": config.gpu_id,
        },
    )
    try:
        worker_runtime.wait_until_ready(
            timeout_seconds=config.vllm_startup_timeout_seconds
        )
    except WorkerError as exc:
        close_created_runtime()
        logger.error(
            "worker startup vLLM readiness failed",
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
        raise
    except Exception as exc:
        close_created_runtime()
        startup_error = WorkerStartupError(
            f"internal vLLM server failed to become ready: {exc}"
        )
        logger.error(
            "worker startup vLLM readiness failed",
            extra={
                "event": "worker.startup.failed",
                "component": COMPONENT,
                "worker_id": config.worker_id,
                "model_id": config.model_id,
                "adapter": config.adapter,
                "error_code": startup_error.code,
                "error_type": startup_error.error_type,
                "error": str(startup_error),
            },
        )
        raise startup_error from exc

    adapter = VoxtralVllmAdapter()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            close = getattr(worker_runtime, "close", None)
            if close is not None:
                await asyncio.to_thread(close)

    app = FastAPI(
        title="ASR vLLM worker",
        version=WORKER_VERSION,
        docs_url=None,
        redoc_url=None,
        openapi_url=None,
        lifespan=lifespan,
    )
    app.state.worker_config = config
    app.state.snapshot = snapshot
    app.state.runtime = worker_runtime
    app.state.adapter = adapter

    logger.info(
        "worker startup loaded model",
        extra={
            "event": "worker.startup.loaded",
            "component": COMPONENT,
            "worker_id": config.worker_id,
            "model_id": config.model_id,
            "adapter": config.adapter,
            "gpu_id": config.gpu_id,
        },
    )

    def require_token(request: Request) -> None:
        token = parse_bearer_token(request.headers.get("authorization"))
        if token is None or not hmac.compare_digest(
            token.encode("utf-8"), config.internal_token.encode("utf-8")
        ):
            raise _unauthorized_error()

    @app.exception_handler(WorkerError)
    async def worker_error_handler(request: Request, exc: WorkerError) -> JSONResponse:
        request.state.error_code = exc.code
        request.state.error_type = exc.error_type
        return _error_response(exc)

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(
        request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        body = getattr(exc, "body", None)
        if isinstance(body, dict):
            body_request_id = validate_request_id(body.get("request_id"))
            if body_request_id is not None:
                request.state.request_id = body_request_id
        error = InvalidRequestError("invalid transcription request shape")
        request.state.error_code = error.code
        return _error_response(error)

    @app.exception_handler(StarletteHTTPException)
    async def http_error_handler(
        request: Request, exc: StarletteHTTPException
    ) -> JSONResponse:
        error = WorkerError(
            str(exc.detail),
            status_code=exc.status_code,
            code=http_error_code(exc.status_code),
            retryable=False,
        )
        request.state.error_code = error.code
        return _error_response(error)

    @app.exception_handler(Exception)
    async def unexpected_error_handler(
        request: Request, _exc: Exception
    ) -> JSONResponse:
        error = RuntimeFailureError("The worker runtime failed unexpectedly.")
        request.state.error_code = error.code
        return _error_response(error)

    @app.middleware("http")
    async def request_logging_middleware(request: Request, call_next: Any) -> Any:
        started = time.perf_counter()
        request.state.request_id = resolve_request_id(
            request.headers.get("x-request-id")
        )
        if request.headers.get(CAPABILITY_PROBE_HEADER) == CAPABILITY_PROBE_VALUE:
            return await call_next(request)
        request_context: dict[str, Any] = {
            "component": COMPONENT,
            "worker_id": config.worker_id,
            "model_id": getattr(request.state, "model_id", config.model_id),
            "request_id": request.state.request_id,
            "method": request.method,
            "path": request.url.path,
        }
        try:
            response = await call_next(request)
        except Exception:
            duration_ms = round((time.perf_counter() - started) * 1000, 3)
            request_id = getattr(request.state, "request_id", None)
            logger.error(
                "worker request failed",
                extra={
                    **request_context,
                    "request_id": request_id,
                    "event": "request.failed",
                    "status_code": 500,
                    "duration_ms": duration_ms,
                    "error_code": "worker_failure",
                    "chunk_count": getattr(request.state, "chunk_count", None),
                },
            )
            raise

        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        status_code = int(response.status_code)
        request_id = getattr(request.state, "request_id", None)
        response.headers["X-Request-ID"] = request_id or ""
        event = "request.completed" if status_code < 400 else "request.failed"
        extra: dict[str, Any] = {
            **request_context,
            "request_id": request_id,
            "event": event,
            "status_code": status_code,
            "duration_ms": duration_ms,
            "error_code": getattr(request.state, "error_code", None),
            "error_type": getattr(request.state, "error_type", None),
            "chunk_count": getattr(request.state, "chunk_count", None),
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
        "/health",
        response_model=WorkerHealth,
        dependencies=[Depends(require_token)],
    )
    async def health() -> WorkerHealth:
        healthy = await asyncio.to_thread(worker_runtime.is_ready)
        if not healthy:
            raise WorkerUnhealthyError(
                "The internal vLLM server is not ready or has stopped."
            )
        return WorkerHealth(status="ok", version=WORKER_VERSION)

    @app.get(
        "/capabilities",
        response_model=WorkerCapabilities,
        dependencies=[Depends(require_token)],
    )
    async def capabilities() -> WorkerCapabilities:
        capability_map = default_capabilities()
        capability_map["prompt_support"] = True
        return WorkerCapabilities(
            worker=WORKER_NAME,
            version=WORKER_VERSION,
            adapters=[config.adapter],
            supports_segments=True,
            supports_language=True,
            capabilities=capability_map,
            languages=[],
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
        request.state.chunk_count = len(body.chunks)
        if body.model.id != config.model_id:
            raise ModelMismatchError(
                "model.id does not match the model loaded by this worker."
            )
        try:
            requested_path = Path(body.model.path)
            path_matches = requested_path == config.model_path
            if not path_matches:
                path_matches = requested_path.resolve(strict=False) == snapshot.path
        except OSError:
            path_matches = False
        if not path_matches:
            raise ModelMismatchError(
                "model.path does not match the model loaded by this worker."
            )

        request_options = dict(body.options.adapter_options)
        if body.options.prompt is not None:
            request_options["prompt"] = body.options.prompt
        if body.options.temperature is not None:
            request_options["temperature"] = body.options.temperature
        adapter_options = parse_adapter_options(request_options)
        adapter.validate_language_hint(body.options.language)
        _validate_chunks(body.chunks)
        audio_chunks = [validate_chunk_audio(chunk) for chunk in body.chunks]

        results = await asyncio.to_thread(
            adapter.transcribe,
            audio_chunks,
            runtime=worker_runtime,
            language_hint=body.options.language,
            options=adapter_options,
            default_batch_size=config.batch_size,
        )
        chunk_results = [
            WorkerChunkResult(
                id=result.id,
                text=result.text,
                language=result.language,
            )
            for result in results
        ]
        response_language = next(
            (
                result.language
                for result in chunk_results
                if result.language is not None
            ),
            None,
        )
        return WorkerTranscribeResponse(
            request_id=body.request_id,
            model_id=body.model.id,
            language=response_language,
            chunks=chunk_results,
        )

    return app


__all__ = [
    "COMPONENT",
    "WORKER_NAME",
    "WORKER_VERSION",
    "create_worker_app",
]
