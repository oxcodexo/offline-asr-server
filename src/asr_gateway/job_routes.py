"""HTTP routes for durable asynchronous transcription jobs."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import uuid
from dataclasses import dataclass
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, Depends, Query, Request, Response, UploadFile
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile as StarletteUploadFile

from asr_gateway.auth import require_api_key
from asr_gateway.config import ApiPrincipal
from asr_gateway.errors import ApiError
from asr_gateway.ingest import (
    decode_base64_audio,
    safe_suffix,
    save_upload,
    validate_job_audio_duration,
)
from asr_gateway.job_manager import job_work_directory
from asr_gateway.job_store import JobRecord, JobStatus, JobStore
from asr_gateway.request_context import (
    get_capability_resolver,
    get_job_manager,
    get_job_store,
    get_registry,
    get_schedulers,
    get_settings,
)
from asr_gateway.scheduler import ModelScheduler
from asr_gateway.url_fetch import fetch_allowed_url
from asr_gateway.validation import (
    ensure_model_allowed,
    parse_adapter_options_value,
    parse_temperature,
    resolve_model_reference,
    unsupported_streaming_error,
    validate_language_hint,
    validate_requested_capabilities,
    validate_response_format,
)

logger = logging.getLogger("asr_gateway.jobs.http")

AudioKind = Literal["file", "base64", "url"]


@dataclass(frozen=True)
class ExtractedAudio:
    kind: AudioKind
    param: str
    filename: str | None = None
    base64_data: str | None = None
    url: str | None = None


@dataclass(frozen=True)
class ParsedSubmission:
    model_reference: str
    language: str | None
    adapter_options_raw: object
    kind: AudioKind
    audio_param: str
    upload: UploadFile | None = None
    filename: str | None = None
    base64_data: str | None = None
    url: str | None = None
    prompt: str | None = None
    stream: bool = False
    timestamp_granularities: tuple[str, ...] = ()
    diarization: bool = False
    diarize: bool = False
    task: str = "transcribe"
    translation: bool = False
    target_language: str | None = None
    alignment: bool = False
    refinement: bool = False
    vocal_isolation: bool = False
    dictation: bool = False
    language_detection: bool = False
    temperature: float | None = None
    response_format: str = "json"


def _parse_bool_option(value: object, *, name: str) -> bool:
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"", "false", "0", "no", "off"}:
            return False
        if lowered in {"true", "1", "yes", "on"}:
            return True
    raise ApiError(
        422,
        f"{name} must be a boolean.",
        code="invalid_request",
        param=name,
    )


def _parse_optional_string_option(mapping: Any, name: str) -> str | None:
    value = mapping.get(name)
    if value is None:
        return None
    if isinstance(value, str):
        return value
    raise ApiError(
        422,
        f"{name} must be a string.",
        code="invalid_request",
        param=name,
    )


def _parse_timestamp_granularities(mapping: Any) -> tuple[str, ...]:
    values: list[str] = []
    for key in ("timestamp_granularities", "timestamp_granularities[]"):
        if key not in mapping:
            continue
        raw = mapping.get(key)
        if raw is None:
            continue
        if isinstance(raw, str):
            values.append(raw)
        elif isinstance(raw, (list, tuple)):
            for item in raw:
                if not isinstance(item, str):
                    raise ApiError(
                        422,
                        "timestamp_granularities must contain strings.",
                        code="unsupported_capability",
                        param="timestamp_granularities[]",
                    )
                values.append(item)
        else:
            raise ApiError(
                422,
                "timestamp_granularities must be a string or list of strings.",
                code="unsupported_capability",
                param="timestamp_granularities[]",
            )
    return tuple(values)


def serialize_job(job: JobRecord) -> dict[str, Any]:
    error = None
    if job.error_code is not None:
        error = {"code": job.error_code, "message": job.error_message or ""}
    return {
        "id": job.id,
        "object": "job",
        "status": job.status.value,
        "model": job.model,
        "language": job.language,
        "task": job.task,
        "prompt": job.prompt,
        "temperature": job.temperature,
        "response_format": job.response_format,
        "adapter_options": job.adapter_options,
        "created_at": job.created_at,
        "updated_at": job.updated_at,
        "started_at": job.started_at,
        "finished_at": job.finished_at,
        "expires_at": job.expires_at,
        "duration_seconds": job.duration_seconds,
        "cancel_requested": job.cancel_requested,
        "progress": {
            "completed_chunks": job.completed_chunks,
            "total_chunks": job.total_chunks,
        },
        "completed_chunks": job.completed_chunks,
        "total_chunks": job.total_chunks,
        "result": job.result,
        "error": error,
    }


def _job_for_principal(
    store: JobStore, job_id: str, principal: ApiPrincipal
) -> JobRecord | None:
    if principal.key_id is not None:
        return store.get_job_for_key(
            job_id, owner_key_id=principal.key_id, fallback_label=principal.label
        )
    return store.get_job_for_owner(job_id, principal.label)


def _job_not_found() -> ApiError:
    return ApiError(
        404,
        "The requested job does not exist.",
        code="job_not_found",
        param="job_id",
    )


def register_job_routes(v1: APIRouter) -> None:
    @v1.post("/jobs", status_code=202)
    async def create_job(
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
    ) -> JSONResponse:
        settings = get_settings(request)
        registry = get_registry(request)
        store = get_job_store(request)
        manager = get_job_manager(request)
        schedulers = get_schedulers(request)
        upload_file: UploadFile | None = None
        job_id = uuid.uuid4().hex
        request.state.job_id = job_id
        work_directory = job_work_directory(settings.state_directory, job_id)
        reserved = False
        queue_reserved = False
        queue_scheduler: ModelScheduler | None = None
        created = False
        try:
            submission = await _parse_submission(request)
            upload_file = submission.upload
            adapter_options = parse_adapter_options_value(
                submission.adapter_options_raw
            )
            resolved_model = resolve_model_reference(
                registry, submission.model_reference
            )
            request.state.model_id = resolved_model.id
            ensure_model_allowed(principal, resolved_model)
            if submission.stream:
                raise unsupported_streaming_error()
            effective = await get_capability_resolver(request).resolve(resolved_model)
            language_hint = validate_language_hint(
                resolved_model,
                submission.language,
                languages=effective.languages,
                languages_restricted=effective.languages_restricted,
            )
            validate_requested_capabilities(
                resolved_model,
                timestamp_granularities=(
                    list(submission.timestamp_granularities)
                    if submission.timestamp_granularities
                    else ["segment"]
                ),
                diarization=submission.diarization,
                diarize=submission.diarize,
                task=submission.task,
                translation=submission.translation,
                prompt=submission.prompt,
                stream=submission.stream,
                target_language=submission.target_language,
                alignment=submission.alignment,
                refinement=submission.refinement,
                vocal_isolation=submission.vocal_isolation,
                dictation=submission.dictation,
                language_detection=submission.language_detection,
                language=language_hint,
                capabilities=effective.capabilities,
                languages=effective.languages,
            )
            if resolved_model.path is None:
                raise ApiError(
                    500,
                    "The selected model has no configured path.",
                    error_type="server_error",
                    code="model_misconfigured",
                )

            queue_scheduler = schedulers.get(resolved_model.id)
            if queue_scheduler is None or not queue_scheduler.reserve_async_job(job_id):
                raise ApiError(
                    503,
                    f"The async job queue for model {resolved_model.id!r} is full. Retry later.",
                    error_type="server_error",
                    code="queue_full",
                    headers={"Retry-After": "5"},
                )
            queue_reserved = True
            limits = settings.gateway.limits
            manager.protect_pending_job(job_id)
            reserved = True
            work_directory.mkdir(parents=True, exist_ok=False)
            upload_path = work_directory / (f"upload{safe_suffix(submission.filename)}")
            if submission.kind == "file":
                if upload_file is None:
                    raise ApiError(
                        422,
                        "The multipart file field is required.",
                        code="missing_file",
                        param="file",
                    )
                await save_upload(upload_file, upload_path, limits.max_upload_bytes)
            elif submission.kind == "base64":
                if submission.base64_data is None:
                    raise ApiError(
                        422,
                        "Base64 audio data is required.",
                        code="missing_audio",
                        param="audio",
                    )
                max_base64 = min(limits.max_base64_bytes, limits.max_upload_bytes)
                decoded = decode_base64_audio(
                    submission.base64_data,
                    max_bytes=max_base64,
                    param=submission.audio_param,
                )
                await asyncio.to_thread(upload_path.write_bytes, decoded)
            else:
                if submission.url is None:
                    raise ApiError(
                        422,
                        "An audio URL is required.",
                        code="missing_audio",
                        param="url",
                    )
                await fetch_allowed_url(
                    submission.url,
                    upload_path,
                    settings=settings.gateway.url_fetch,
                    max_bytes=limits.max_upload_bytes,
                )

            await validate_job_audio_duration(
                upload_path,
                max_duration_seconds=limits.max_duration_seconds,
                param=submission.audio_param,
            )
            record = store.create_job(
                job_id=job_id,
                owner=principal.label,
                owner_key_id=principal.key_id,
                model=resolved_model.id,
                language=language_hint,
                adapter_options=adapter_options,
                created_at=manager.now(),
                upload_path=str(upload_path),
                request_id=request.state.request_id,
                prompt=(
                    submission.prompt
                    if submission.prompt is not None and submission.prompt.strip()
                    else None
                ),
                temperature=submission.temperature,
                response_format=submission.response_format,
                task=submission.task.strip().lower() or "transcribe",
            )
            created = True
            manager.notify()
            logger.info(
                "job.queued",
                extra={
                    "event": "job.queued",
                    "job_id": job_id,
                    "model_id": resolved_model.id,
                    "api_key_label": principal.label,
                    "request_id": request.state.request_id,
                },
            )
            return JSONResponse(status_code=202, content=serialize_job(record))
        finally:
            if upload_file is not None:
                await upload_file.close()
            if not created:
                shutil.rmtree(work_directory, ignore_errors=True)
                if queue_reserved and queue_scheduler is not None:
                    queue_scheduler.release_queued_reservation(job_id)
            if reserved:
                manager.unprotect_pending_job(job_id)

    @v1.get("/jobs")
    async def list_jobs(
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
        status: str | None = None,
        model: str | None = None,
        limit: Annotated[int, Query(ge=1, le=100)] = 20,
        offset: Annotated[int, Query(ge=0)] = 0,
    ) -> dict[str, Any]:
        store = get_job_store(request)
        status_filter: JobStatus | None = None
        if status is not None:
            try:
                status_filter = JobStatus(status.strip().lower())
            except ValueError:
                allowed = ", ".join(item.value for item in JobStatus)
                raise ApiError(
                    422,
                    f"Invalid job status {status!r}. Allowed values: {allowed}.",
                    code="invalid_status",
                    param="status",
                ) from None
        model_filter: str | None = None
        if model is not None:
            stripped = model.strip()
            if stripped:
                resolved = get_registry(request).resolve(stripped)
                model_filter = resolved.id if resolved is not None else stripped
            else:
                model_filter = ""
        if principal.key_id is not None:
            records, total = store.list_jobs(
                owner_key_id=principal.key_id,
                owner_label=principal.label,
                status=status_filter,
                model=model_filter,
                limit=limit,
                offset=offset,
            )
        else:
            records, total = store.list_jobs(
                owner=principal.label,
                status=status_filter,
                model=model_filter,
                limit=limit,
                offset=offset,
            )
        return {
            "object": "list",
            "data": [serialize_job(record) for record in records],
            "total": total,
            "limit": limit,
            "offset": offset,
            "has_more": offset + len(records) < total,
        }

    @v1.get("/jobs/{job_id}")
    async def get_job(
        job_id: str,
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
    ) -> dict[str, Any]:
        request.state.job_id = job_id
        record = _job_for_principal(get_job_store(request), job_id, principal)
        if record is None:
            raise _job_not_found()
        return serialize_job(record)

    @v1.post("/jobs/{job_id}/cancel")
    async def cancel_job(
        job_id: str,
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
    ) -> dict[str, Any]:
        request.state.job_id = job_id
        settings = get_settings(request)
        manager = get_job_manager(request)
        store = get_job_store(request)
        if _job_for_principal(store, job_id, principal) is None:
            raise _job_not_found()
        outcome = store.cancel_job(
            job_id,
            owner=None if principal.key_id is not None else principal.label,
            owner_key_id=principal.key_id,
            now=manager.now(),
            retention_seconds=settings.gateway.jobs.retention_seconds,
        )
        if outcome is None:
            raise _job_not_found()
        if outcome.action == "queued_cancelled":
            manager.on_job_cancelled(job_id, queued=True)
            manager.discard_job_directory(job_id)
        elif outcome.action == "cancel_requested":
            manager.on_job_cancelled(job_id, queued=False)
        return serialize_job(outcome.job)

    @v1.delete("/jobs/{job_id}", status_code=204)
    async def delete_job(
        job_id: str,
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
    ) -> Response:
        request.state.job_id = job_id
        manager = get_job_manager(request)
        store = get_job_store(request)
        record = _job_for_principal(store, job_id, principal)
        if record is None:
            raise _job_not_found()
        await manager.abort_job(job_id)
        manager.discard_job_directory(job_id)
        deleted = store.delete_job(
            job_id,
            owner=None if principal.key_id is not None else principal.label,
            owner_key_id=principal.key_id,
        )
        if deleted is None:
            raise _job_not_found()
        return Response(status_code=204)


async def _parse_submission(request: Request) -> ParsedSubmission:
    content_type = (
        (request.headers.get("content-type") or "").split(";", 1)[0].strip().lower()
    )
    if content_type == "application/json":
        return await _parse_json_submission(request)
    if content_type == "multipart/form-data":
        return await _parse_form_submission(request)
    raise ApiError(
        415,
        "POST /v1/jobs requires multipart/form-data or application/json.",
        code="unsupported_media_type",
    )


def _parse_model_reference(raw_model: object) -> str:
    return raw_model if isinstance(raw_model, str) else ""


def _parse_language_value(raw_language: object) -> str | None:
    if raw_language is None:
        return None
    if isinstance(raw_language, str):
        return raw_language
    raise ApiError(
        422,
        "language must be a string.",
        code="invalid_language",
        param="language",
    )


async def _parse_form_submission(request: Request) -> ParsedSubmission:
    try:
        form = await request.form()
    except Exception:
        raise ApiError(
            422,
            "Invalid multipart form body.",
            code="invalid_request",
        ) from None
    file_value = form.get("file")
    if not isinstance(file_value, StarletteUploadFile):
        raise ApiError(
            422,
            "The multipart file field is required.",
            code="missing_file",
            param="file",
        )
    upload = cast(UploadFile, file_value)
    try:
        return ParsedSubmission(
            model_reference=_parse_model_reference(form.get("model")),
            language=_parse_language_value(form.get("language")),
            adapter_options_raw=form.get("adapter_options"),
            temperature=parse_temperature(form.get("temperature")),
            response_format=validate_response_format(
                _parse_optional_string_option(form, "response_format")
            ),
            kind="file",
            audio_param="file",
            upload=upload,
            filename=upload.filename,
            prompt=_parse_optional_string_option(form, "prompt"),
            stream=_parse_bool_option(form.get("stream"), name="stream"),
            timestamp_granularities=_parse_timestamp_granularities(form),
            diarization=_parse_bool_option(form.get("diarization"), name="diarization"),
            diarize=_parse_bool_option(form.get("diarize"), name="diarize"),
            task=_parse_optional_string_option(form, "task") or "transcribe",
            translation=_parse_bool_option(form.get("translation"), name="translation"),
            target_language=_parse_optional_string_option(form, "target_language"),
            alignment=_parse_bool_option(form.get("alignment"), name="alignment"),
            refinement=_parse_bool_option(form.get("refinement"), name="refinement"),
            vocal_isolation=_parse_bool_option(
                form.get("vocal_isolation"), name="vocal_isolation"
            ),
            dictation=_parse_bool_option(form.get("dictation"), name="dictation"),
            language_detection=_parse_bool_option(
                form.get("language_detection"), name="language_detection"
            ),
        )
    except BaseException:
        await upload.close()
        raise


async def _parse_json_submission(request: Request) -> ParsedSubmission:
    try:
        payload = await request.json()
    except (json.JSONDecodeError, ValueError):
        raise ApiError(
            422,
            "The request body must be valid JSON.",
            code="invalid_request",
        ) from None
    if not isinstance(payload, dict):
        raise ApiError(
            422,
            "The JSON request body must be an object.",
            code="invalid_request",
        )
    audio = _extract_json_audio(payload)
    return ParsedSubmission(
        model_reference=_parse_model_reference(payload.get("model")),
        language=_parse_language_value(payload.get("language")),
        adapter_options_raw=payload.get("adapter_options"),
        temperature=parse_temperature(payload.get("temperature")),
        response_format=validate_response_format(
            _parse_optional_string_option(payload, "response_format")
        ),
        kind=audio.kind,
        audio_param=audio.param,
        filename=audio.filename,
        base64_data=audio.base64_data,
        url=audio.url,
        prompt=_parse_optional_string_option(payload, "prompt"),
        stream=_parse_bool_option(payload.get("stream"), name="stream"),
        timestamp_granularities=_parse_timestamp_granularities(payload),
        diarization=_parse_bool_option(payload.get("diarization"), name="diarization"),
        diarize=_parse_bool_option(payload.get("diarize"), name="diarize"),
        task=_parse_optional_string_option(payload, "task") or "transcribe",
        translation=_parse_bool_option(payload.get("translation"), name="translation"),
        target_language=_parse_optional_string_option(payload, "target_language"),
        alignment=_parse_bool_option(payload.get("alignment"), name="alignment"),
        refinement=_parse_bool_option(payload.get("refinement"), name="refinement"),
        vocal_isolation=_parse_bool_option(
            payload.get("vocal_isolation"), name="vocal_isolation"
        ),
        dictation=_parse_bool_option(payload.get("dictation"), name="dictation"),
        language_detection=_parse_bool_option(
            payload.get("language_detection"), name="language_detection"
        ),
    )


def _extract_json_audio(payload: dict[str, Any]) -> ExtractedAudio:
    base64_candidates: list[tuple[str, object]] = []
    url_candidates: list[tuple[str, object]] = []
    filename = (
        payload.get("filename") if isinstance(payload.get("filename"), str) else None
    )

    for key in ("audio_base64", "base64", "audio_data"):
        if key in payload and payload[key] is not None:
            base64_candidates.append((key, payload[key]))
    for key in ("audio_url", "url"):
        if key in payload and payload[key] is not None:
            url_candidates.append((key, payload[key]))

    if "audio" in payload and payload["audio"] is not None:
        audio_value = payload["audio"]
        if isinstance(audio_value, dict):
            nested_filename = audio_value.get("filename")
            if filename is None and isinstance(nested_filename, str):
                filename = nested_filename
            for key in ("base64", "data", "content", "audio_base64"):
                if key in audio_value and audio_value[key] is not None:
                    base64_candidates.append((key, audio_value[key]))
            for key in ("url", "audio_url"):
                if key in audio_value and audio_value[key] is not None:
                    url_candidates.append((key, audio_value[key]))
        elif isinstance(audio_value, str):
            lowered = audio_value.lstrip().lower()
            if lowered.startswith("http://") or lowered.startswith("https://"):
                url_candidates.append(("audio", audio_value))
            else:
                base64_candidates.append(("audio", audio_value))
        else:
            raise ApiError(
                422,
                "audio must be a base64 string, a data URL, a URL, or an object.",
                code="invalid_audio",
                param="audio",
            )

    if base64_candidates and url_candidates:
        raise ApiError(
            422,
            "Provide audio as either base64 or a URL, not both.",
            code="ambiguous_audio",
            param="audio",
        )
    if len(base64_candidates) > 1:
        raise ApiError(
            422,
            "Provide only one base64 audio field.",
            code="ambiguous_audio",
            param="audio",
        )
    if len(url_candidates) > 1:
        raise ApiError(
            422,
            "Provide only one audio URL field.",
            code="ambiguous_audio",
            param="url",
        )
    if base64_candidates:
        field_name, raw_value = base64_candidates[0]
        if not isinstance(raw_value, str):
            raise ApiError(
                422,
                f"{field_name} must be a base64 string.",
                code="invalid_base64",
                param=field_name,
            )
        return ExtractedAudio(
            kind="base64",
            param=field_name,
            filename=filename,
            base64_data=raw_value,
        )
    if url_candidates:
        field_name, raw_value = url_candidates[0]
        if not isinstance(raw_value, str):
            raise ApiError(
                422,
                f"{field_name} must be a URL string.",
                code="invalid_url",
                param=field_name,
            )
        return ExtractedAudio(
            kind="url",
            param=field_name,
            filename=filename,
            url=raw_value,
        )
    raise ApiError(
        422,
        "Audio input is required as base64 or an allowlisted URL.",
        code="missing_audio",
        param="audio",
    )


__all__ = ["register_job_routes", "serialize_job"]
