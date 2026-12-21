"""FastAPI gateway application."""

from __future__ import annotations

import logging
import shutil
import time
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, FastAPI, File, Form, Request, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from asr_contracts import (
    WorkerChunk,
    WorkerModel,
    WorkerTranscribeOptions,
    WorkerTranscribeRequest,
)
from asr_gateway.auth import require_api_key
from asr_gateway.config import Settings, load_settings
from asr_gateway.errors import ApiError, install_exception_handlers
from asr_gateway.ingest import prepare_audio, safe_suffix, save_upload
from asr_gateway.manifest import ModelRegistry
from asr_gateway.middleware import install_request_context_middleware
from asr_gateway.request_context import (
    get_registry,
    get_request_id,
    get_settings,
    get_worker_client,
)
from asr_gateway.worker_client import WorkerClient, WorkerError

logger = logging.getLogger("asr_gateway.http")

SUPPORTED_RESPONSE_FORMATS = {"json", "text"}


def create_app(config_path: Path, secrets_path: Path) -> FastAPI:
    settings = load_settings(config_path, secrets_path)
    return create_app_from_settings(settings)


def create_app_from_settings(settings: Settings) -> FastAPI:
    app = FastAPI(title="ASR Gateway", version="0.1.0")
    app.state.settings = settings
    app.state.registry = ModelRegistry(settings.manifest.models)
    app.state.worker_client = WorkerClient(
        internal_token=settings.internal_token,
        request_timeout_seconds=settings.gateway.worker.request_timeout_seconds,
    )
    app.state.created_at = int(time.time())

    install_request_context_middleware(app)
    install_exception_handlers(app)

    v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])

    @v1.get("/models")
    async def list_models(request: Request) -> dict[str, object]:
        return {
            "object": "list",
            "data": [
                {
                    "id": model.id,
                    "object": "model",
                    "created": request.app.state.created_at,
                    "owned_by": "asr-gateway",
                }
                for model in get_registry(request).enabled_models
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
        settings = get_settings(request)
        model_reference = model.strip()
        if not model_reference:
            raise ApiError(
                422,
                "The model field must not be empty.",
                code="invalid_model",
                param="model",
            )

        resolved_model = get_registry(request).resolve(model_reference)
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
        limits = settings.gateway.limits
        work_directory = settings.state_directory / "requests" / uuid.uuid4().hex
        upload_path = work_directory / f"upload{safe_suffix(file.filename)}"
        normalized_path = work_directory / "normalized.wav"

        try:
            work_directory.mkdir(parents=True)
            await save_upload(file, upload_path, limits.max_upload_bytes)
            duration_seconds = await prepare_audio(
                upload_path,
                normalized_path,
                sync_max_duration_seconds=limits.sync_max_duration_seconds,
            )
            if resolved_model.path is None:
                raise ApiError(
                    500,
                    "The selected model has no configured path.",
                    error_type="server_error",
                    code="model_misconfigured",
                )
            worker_request = WorkerTranscribeRequest(
                request_id=get_request_id(request),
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
                result = await get_worker_client(request).transcribe(
                    resolved_model, worker_request
                )
            except WorkerError as exc:
                logger.warning(
                    "worker.transcription_failed",
                    extra={
                        "event": "worker.transcription_failed",
                        "request_id": get_request_id(request),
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
