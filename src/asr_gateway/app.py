"""FastAPI gateway application."""

from __future__ import annotations

import asyncio
import logging
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Annotated, cast

from fastapi import APIRouter, Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response
from starlette.middleware.base import RequestResponseEndpoint

from asr_contracts import (
    WorkerChunk,
    WorkerModel,
    WorkerTranscribeOptions,
    WorkerTranscribeRequest,
)
from asr_gateway.audio import (
    AudioNormalizeError,
    AudioProbeError,
    normalize_to_wav_16k_mono,
    probe_duration,
)
from asr_gateway.config import ApiPrincipal, Settings, load_settings
from asr_gateway.errors import ApiError, error_envelope, install_exception_handlers
from asr_gateway.manifest import ModelRegistry
from asr_gateway.worker_client import WorkerClient, WorkerError

logger = logging.getLogger("asr_gateway.http")

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
UPLOAD_SUFFIX_PATTERN = re.compile(r"^\.[a-z0-9]{1,8}$")
SUPPORTED_RESPONSE_FORMATS = {"json", "text"}


def create_app(config_path: Path, secrets_path: Path) -> FastAPI:
    settings = load_settings(config_path, secrets_path)
    return create_app_from_settings(settings)


def create_app_from_settings(settings: Settings) -> FastAPI:
    registry = ModelRegistry(settings.manifest.models)
    worker_client = WorkerClient(
        internal_token=settings.internal_token,
        request_timeout_seconds=settings.gateway.worker.request_timeout_seconds,
    )

    app = FastAPI(title="ASR Gateway", version="0.1.0")
    app.state.settings = settings
    app.state.registry = registry
    app.state.worker_client = worker_client
    app.state.created_at = int(time.time())

    @app.middleware("http")
    async def request_context(
        request: Request, call_next: RequestResponseEndpoint
    ) -> Response:
        incoming_request_id = request.headers.get("x-request-id")
        if incoming_request_id and REQUEST_ID_PATTERN.fullmatch(incoming_request_id):
            request_id = incoming_request_id
        else:
            request_id = uuid.uuid4().hex
        request.state.request_id = request_id
        started = time.perf_counter()
        logger.info(
            "request.started",
            extra={
                "event": "request.started",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
            },
        )
        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "request.failed",
                extra={
                    "event": "request.failed",
                    "request_id": request_id,
                    "method": request.method,
                    "path": request.url.path,
                },
            )
            response = JSONResponse(
                status_code=500,
                content=error_envelope(
                    "Internal server error.",
                    error_type="server_error",
                    code="internal_error",
                    param=None,
                ),
            )
        duration_ms = round((time.perf_counter() - started) * 1000, 3)
        response.headers["X-Request-ID"] = request_id
        logger.info(
            "request.completed",
            extra={
                "event": "request.completed",
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "api_key_label": getattr(request.state, "api_key_label", None),
                "model_id": getattr(request.state, "model_id", None),
            },
        )
        return response

    install_exception_handlers(app)

    v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])

    @v1.get("/models")
    async def list_models(request: Request) -> dict[str, object]:
        registry = _registry(request)
        return {
            "object": "list",
            "data": [
                {
                    "id": model.id,
                    "object": "model",
                    "created": request.app.state.created_at,
                    "owned_by": "asr-gateway",
                }
                for model in registry.enabled_models
            ],
        }

    @v1.post("/audio/transcriptions")
    async def transcribe(
        request: Request,
        file: Annotated[UploadFile, File()],
        model: Annotated[str, Form()],
        language: Annotated[str | None, Form()] = None,
        response_format: Annotated[str, Form()] = "json",
    ) -> Response:
        current_settings = _settings(request)
        model_reference = model.strip()
        if not model_reference:
            raise ApiError(
                422,
                "The model field must not be empty.",
                code="invalid_model",
                param="model",
            )

        resolved_model = _registry(request).resolve(model_reference)
        if resolved_model is None:
            raise ApiError(
                404,
                f"The model {model_reference!r} does not exist or is not enabled.",
                code="model_not_found",
                param="model",
            )
        request.state.model_id = resolved_model.id

        requested_format = response_format.strip().lower()
        if requested_format not in SUPPORTED_RESPONSE_FORMATS:
            raise ApiError(
                422,
                f"Unsupported response_format {response_format!r}. "
                "Supported formats: json, text.",
                code="unsupported_response_format",
                param="response_format",
            )

        language_hint = language.strip() if language and language.strip() else None
        work_directory = current_settings.state_directory / "requests" / uuid.uuid4().hex
        work_directory.mkdir(parents=True)
        upload_path = work_directory / f"upload{_safe_suffix(file.filename)}"
        normalized_path = work_directory / "normalized.wav"

        try:
            await _save_upload(file, upload_path, current_settings.gateway.limits.max_upload_bytes)
            duration_seconds = await _prepare_audio(
                upload_path,
                normalized_path,
                sync_max_duration_seconds=(
                    current_settings.gateway.limits.sync_max_duration_seconds
                ),
            )
            worker_request = WorkerTranscribeRequest(
                request_id=_request_id(request),
                model=WorkerModel(
                    id=resolved_model.id,
                    path=str(resolved_model.path),
                ),
                chunks=[
                    WorkerChunk(
                        id="chunk-000",
                        path=str(normalized_path),
                        start=0.0,
                        end=duration_seconds,
                    )
                ],
                options=WorkerTranscribeOptions(language=language_hint),
            )
            try:
                result = await request.app.state.worker_client.transcribe(
                    resolved_model, worker_request
                )
            except WorkerError as exc:
                logger.warning(
                    "worker.transcription_failed",
                    extra={
                        "event": "worker.transcription_failed",
                        "request_id": _request_id(request),
                        "model_id": resolved_model.id,
                        "status_code": exc.status_code,
                    },
                )
                raise ApiError(
                    503,
                    "The transcription worker is unavailable. Retry the request.",
                    error_type="server_error",
                    code="worker_unavailable",
                    headers={"Retry-After": "5"},
                ) from None

            text = " ".join(chunk.text.strip() for chunk in result.chunks).strip()
            if requested_format == "text":
                return PlainTextResponse(text)
            return JSONResponse({"text": text})
        finally:
            try:
                await file.close()
            finally:
                shutil.rmtree(work_directory, ignore_errors=True)

    app.include_router(v1)
    return app


async def require_api_key(request: Request) -> ApiPrincipal:
    settings = _settings(request)
    authorization = request.headers.get("authorization")
    if not authorization:
        raise ApiError(
            401,
            "Missing bearer API key. Provide an Authorization: Bearer <key> header.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    scheme, _, presented = authorization.partition(" ")
    if scheme.lower() != "bearer" or not presented.strip():
        raise ApiError(
            401,
            "Invalid Authorization header. Use a bearer API key.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    principal = settings.authenticate(presented.strip())
    if principal is None:
        raise ApiError(
            401,
            "Incorrect API key provided.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    request.state.api_key_label = principal.label
    return principal


async def _save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> None:
    total = 0
    with destination.open("wb") as output:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ApiError(
                    413,
                    f"Uploaded file exceeds the maximum size of {max_bytes} bytes.",
                    code="file_too_large",
                    param="file",
                )
            output.write(chunk)
    if total == 0:
        raise ApiError(
            422,
            "The uploaded file is empty.",
            code="empty_file",
            param="file",
        )


async def _prepare_audio(
    upload_path: Path,
    normalized_path: Path,
    *,
    sync_max_duration_seconds: float,
) -> float:
    try:
        try:
            upload_duration = await asyncio.to_thread(probe_duration, upload_path)
        except AudioProbeError:
            raise ApiError(
                415,
                "Unsupported or undecodable audio file.",
                code="unsupported_audio_format",
                param="file",
            ) from None
        if upload_duration > sync_max_duration_seconds:
            raise ApiError(
                422,
                f"Audio duration {upload_duration:.1f}s exceeds the synchronous limit of "
                f"{sync_max_duration_seconds:.1f}s. Submit longer audio to POST /v1/jobs.",
                code="sync_duration_exceeded",
                param="file",
            )
        try:
            await asyncio.to_thread(
                normalize_to_wav_16k_mono, upload_path, normalized_path
            )
        except AudioNormalizeError:
            raise ApiError(
                415,
                "Unsupported or undecodable audio file.",
                code="unsupported_audio_format",
                param="file",
            ) from None
    finally:
        upload_path.unlink(missing_ok=True)

    try:
        return await asyncio.to_thread(probe_duration, normalized_path)
    except AudioProbeError:
        raise ApiError(
            422,
            "The uploaded audio could not be normalized.",
            code="invalid_audio",
            param="file",
        ) from None


def _safe_suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if UPLOAD_SUFFIX_PATTERN.fullmatch(suffix):
        return suffix
    return ""


def _request_id(request: Request) -> str:
    return cast(str, request.state.request_id)


def _settings(request: Request) -> Settings:
    return cast(Settings, request.app.state.settings)


def _registry(request: Request) -> ModelRegistry:
    return cast(ModelRegistry, request.app.state.registry)
