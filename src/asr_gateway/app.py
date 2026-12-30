"""FastAPI gateway application."""

from __future__ import annotations

import asyncio
import logging
import shutil
import time
import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import APIRouter, Depends, FastAPI, File, Form, Request, UploadFile, WebSocket
from fastapi.responses import JSONResponse, PlainTextResponse, Response

from asr_contracts import (
    WorkerChunk,
    WorkerModel,
    WorkerTranscribeOptions,
    WorkerTranscribeRequest,
)
from asr_gateway.admin_routes import register_admin_routes
from asr_gateway.admin_sessions import AdminSessionManager
from asr_gateway.admin_ui import (
    install_admin_security_middleware,
    register_admin_ui,
)
from asr_gateway.audit import AuditService
from asr_gateway.auth import require_api_key
from asr_gateway.capabilities import tasks_for_capabilities
from asr_gateway.capability_state import CapabilityResolver
from asr_gateway.catalog import CatalogService, load_initial_manifest
from asr_gateway.chunking import build_chunks
from asr_gateway.config import (
    ApiPrincipal,
    Settings,
    load_settings,
    register_secrets_values,
)
from asr_gateway.control_store import CONTROL_DATABASE_NAME, ControlStore
from asr_gateway.discovery import build_discovery
from asr_gateway.errors import ApiError, install_exception_handlers
from asr_gateway.formats import (
    SEGMENT_RESPONSE_FORMATS,
    Segment,
    render_srt,
    render_vtt,
    segment_payload,
)
from asr_gateway.ingest import prepare_audio, safe_suffix, save_upload
from asr_gateway.job_manager import JobManager
from asr_gateway.job_routes import register_job_routes
from asr_gateway.job_store import JOBS_DATABASE_NAME, JobStore
from asr_gateway.keys import KeyService
from asr_gateway.manifest import ModelRegistry
from asr_gateway.metrics import Metrics
from asr_gateway.middleware import install_request_context_middleware
from asr_gateway.observability import RecentErrorStore
from asr_gateway.postprocess import IdentityPostProcessor, PostProcessor
from asr_gateway.rate_limit import RateLimiter
from asr_gateway.request_context import (
    get_audit_service,
    get_capability_resolver,
    get_job_manager,
    get_metrics,
    get_registry,
    get_request_id,
    get_request_store,
    get_schedulers,
    get_settings,
    get_vad_detector,
    get_worker_client,
    get_worker_router,
)
from asr_gateway.request_routes import (
    register_request_routes,
    request_cancelled_error,
)
from asr_gateway.request_store import TERMINAL_STATUSES as REQUEST_TERMINAL_STATUSES
from asr_gateway.request_store import (
    RequestStatus,
    RequestStore,
)
from asr_gateway.scheduler import (
    SchedulerRegistry,
    SyncRequestCancelled,
    SyncWaitTimeout,
)
from asr_gateway.streaming import (
    StreamingSessionRegistry,
    model_streaming_payload,
    stream_transcription,
    streaming_limits_payload,
)
from asr_gateway.supervisor_client import (
    SupervisorClient,
    SupervisorUnavailable,
    WorkerRoute,
    WorkerStartupFailed,
)
from asr_gateway.vad import SileroVoiceActivityDetector, VoiceActivityDetector
from asr_gateway.validation import (
    ensure_model_allowed,
    parse_adapter_options,
    parse_temperature,
    resolve_model_reference,
    unsupported_streaming_error,
    validate_language_hint,
    validate_requested_capabilities,
    validate_response_format,
)
from asr_gateway.worker_call import WorkerCall
from asr_gateway.worker_client import WorkerClient, WorkerError
from asr_gateway.worker_router import StaticWorkerRouter, SupervisorWorkerRouter

logger = logging.getLogger("asr_gateway.http")

class _TrackedWorkerOperation:
    """Scheduler operation wrapper that marks a sync request running."""

    def __init__(
        self,
        delegate: WorkerCall,
        *,
        on_prepare: Callable[[], Any],
    ) -> None:
        self._delegate = delegate
        self._on_prepare = on_prepare

    async def prepare(self) -> None:
        record = self._on_prepare()
        if record is not None and record.status is RequestStatus.CANCELLED:
            raise SyncRequestCancelled()
        await self._delegate.prepare()

    async def execute(self) -> Any:
        return await self._delegate.execute()

    async def release(self) -> None:
        await self._delegate.release()


def create_app(
    config_path: Path,
    secrets_path: Path,
    *,
    vad_detector: VoiceActivityDetector | None = None,
    clock: Callable[[], float] | None = None,
    post_processor: PostProcessor | None = None,
) -> FastAPI:
    settings = load_settings(config_path, secrets_path)
    return create_app_from_settings(
        settings,
        vad_detector=vad_detector,
        clock=clock,
        post_processor=post_processor,
    )


def create_app_from_settings(
    settings: Settings,
    *,
    vad_detector: VoiceActivityDetector | None = None,
    clock: Callable[[], float] | None = None,
    post_processor: PostProcessor | None = None,
) -> FastAPI:
    register_secrets_values(settings.secrets)

    @asynccontextmanager
    async def lifespan(lifespan_app: FastAPI) -> AsyncIterator[None]:
        await lifespan_app.state.job_manager.start()
        await lifespan_app.state.catalog_service.start()
        try:
            yield
        finally:
            await lifespan_app.state.catalog_service.stop()
            await lifespan_app.state.job_manager.stop()
            await lifespan_app.state.schedulers.close()
            lifespan_app.state.request_store.close()
            lifespan_app.state.job_store.close()
            lifespan_app.state.control_store.close()

    app = FastAPI(
        title="ASR Gateway",
        version="0.1.0",
        lifespan=lifespan,
        docs_url="/docs" if settings.gateway.expose_docs else None,
        redoc_url="/redoc" if settings.gateway.expose_docs else None,
        openapi_url="/openapi.json" if settings.gateway.expose_docs else None,
    )
    app.state.settings = settings
    clock_fn: Callable[[], float] = clock if clock is not None else time.time
    app.state.clock = clock_fn
    app.state.created_at = int(float(app.state.clock()))
    control_store = ControlStore(
        settings.state_directory / CONTROL_DATABASE_NAME,
        clock=lambda: float(app.state.clock()),
    )
    app.state.control_store = control_store
    initial_manifest = load_initial_manifest(control_store, settings.manifest)
    app.state.registry = ModelRegistry(initial_manifest.models)
    app.state.worker_client = WorkerClient(
        internal_token=settings.internal_token,
        request_timeout_seconds=settings.gateway.worker.request_timeout_seconds,
    )
    supervisor_url = settings.gateway.supervisor.url
    if supervisor_url is not None:
        supervisor_client = SupervisorClient(
            supervisor_url,
            internal_token=settings.internal_token,
            request_timeout_seconds=settings.gateway.supervisor.request_timeout_seconds,
            health_timeout_seconds=settings.gateway.supervisor.health_timeout_seconds,
        )
        app.state.worker_router = SupervisorWorkerRouter(supervisor_client)
    else:
        app.state.worker_router = StaticWorkerRouter()
    app.state.capability_resolver = CapabilityResolver(
        worker_client=app.state.worker_client,
        worker_router=app.state.worker_router,
    )
    app.state.vad_detector = (
        vad_detector
        if vad_detector is not None
        else SileroVoiceActivityDetector(
            settings.gateway.vad.model_path,
            parameters=settings.gateway.vad.parameters(),
        )
    )
    app.state.post_processor = (
        post_processor if post_processor is not None else IdentityPostProcessor()
    )
    app.state.streaming_sessions = StreamingSessionRegistry(
        settings.gateway.streaming.max_concurrent_sessions
    )
    app.state.rate_limiter = RateLimiter()
    app.state.metrics = Metrics()
    app.state.recent_errors = RecentErrorStore(
        clock=lambda: float(app.state.clock()),
    )
    app.state.schedulers = SchedulerRegistry(
        initial_manifest.models,
        max_queued_jobs_per_model=settings.gateway.jobs.max_queued_jobs_per_model,
    )
    app.state.job_store = JobStore(settings.state_directory / JOBS_DATABASE_NAME)
    app.state.request_store = RequestStore(
        settings.state_directory / CONTROL_DATABASE_NAME
    )
    app.state.job_manager = JobManager(
        settings=settings,
        store=app.state.job_store,
        registry=app.state.registry,
        vad_detector=app.state.vad_detector,
        worker_router=app.state.worker_router,
        worker_client=app.state.worker_client,
        clock=lambda: float(app.state.clock()),
        schedulers=app.state.schedulers,
        metrics=app.state.metrics,
        recent_errors=app.state.recent_errors,
        request_store=app.state.request_store,
    )
    app.state.audit_service = AuditService(
        control_store,
        retention_days=settings.gateway.admin.audit_retention_days,
        max_rows=settings.gateway.admin.audit_max_rows,
        clock=lambda: float(app.state.clock()),
    )
    app.state.catalog_service = CatalogService(
        settings_manifest_path=settings.gateway.manifest.path,
        store=control_store,
        registry=app.state.registry,
        schedulers=app.state.schedulers,
        job_store=app.state.job_store,
        job_manager=app.state.job_manager,
        worker_router=app.state.worker_router,
        audit=app.state.audit_service,
        clock=lambda: float(app.state.clock()),
        supervisor_configured=supervisor_url is not None,
        max_queued_jobs_per_model=settings.gateway.jobs.max_queued_jobs_per_model,
        retention_seconds=settings.gateway.jobs.retention_seconds,
        models_dir=settings.gateway.manifest.models_dir,
    )
    app.state.key_service = KeyService(
        control_store,
        clock=lambda: float(app.state.clock()),
        canonicalize_models=app.state.catalog_service.canonicalize_models,
    )

    def _audit_expired_key(record: Any) -> None:
        app.state.audit_service.record(
            actor_label="system",
            action="keys.expired",
            target=record.id,
            outcome="success",
            detail={"label": record.label},
        )

    app.state.key_service.set_on_expired(_audit_expired_key)
    legacy_import = app.state.key_service.import_legacy_keys(
        settings.secrets.api.keys,
        audit=lambda **kwargs: app.state.audit_service.record(
            actor_label="system", **kwargs
        ),
    )
    legacy_map = {label: key_id for label, key_id in legacy_import.imported}
    if not legacy_map:
        legacy_map = {
            record.label: record.id
            for record in app.state.key_service.list()
            if record.source == "legacy"
        }
    if legacy_map and app.state.job_store.exists():
        app.state.job_store.backfill_owner_key_ids(legacy_map)
    app.state.catalog_service.set_audit_expired_callback(
        app.state.key_service.audit_expired
    )
    app.state.admin_sessions = AdminSessionManager(
        idle_timeout_seconds=settings.gateway.admin.session_idle_seconds,
        absolute_timeout_seconds=settings.gateway.admin.session_absolute_seconds,
        login_max_failures=settings.gateway.admin.login_max_failures,
        login_window_seconds=settings.gateway.admin.login_window_seconds,
        clock=lambda: float(app.state.clock()),
    )
    app.state.worker_router.gateway_state = app.state

    install_request_context_middleware(app)
    install_exception_handlers(app)
    install_admin_security_middleware(app)

    v1 = APIRouter(prefix="/v1", dependencies=[Depends(require_api_key)])

    @v1.get("/models")
    async def list_models(
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
    ) -> dict[str, object]:
        models = [
            model
            for model in get_registry(request).enabled_models
            if principal.allows_model(model.id, model.aliases)
        ]
        resolved = await get_capability_resolver(request).resolve_many(models)
        streaming_limits = streaming_limits_payload(get_settings(request))
        data: list[dict[str, object]] = []
        for model in models:
            effective = resolved[model.id]
            data.append(
                {
                    "id": model.id,
                    "object": "model",
                    "created": request.app.state.created_at,
                    "owned_by": "asr-gateway",
                    "aliases": list(model.aliases),
                    "languages": list(effective.languages),
                    "capabilities": dict(effective.capabilities),
                    "tasks": tasks_for_capabilities(effective.capabilities),
                    "streaming": model_streaming_payload(
                        effective.capabilities, limits=streaming_limits
                    ),
                }
            )
        return {"object": "list", "data": data}

    @v1.get("/capabilities")
    async def capabilities(
        request: Request,
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
    ) -> dict[str, object]:
        models = [
            model
            for model in get_registry(request).enabled_models
            if principal.allows_model(model.id, model.aliases)
        ]
        return await build_discovery(request, models=models)

    @app.get("/.well-known/asr-capabilities")
    async def well_known_capabilities(request: Request) -> dict[str, object]:
        return await build_discovery(request)

    @v1.post("/audio/transcriptions")
    async def transcribe(
        request: Request,
        file: Annotated[UploadFile, File()],
        model: Annotated[str, Form()],
        principal: Annotated[ApiPrincipal, Depends(require_api_key)],
        language: Annotated[str | None, Form()] = None,
        temperature: Annotated[str | None, Form()] = None,
        response_format: Annotated[str, Form()] = "json",
        timestamp_granularities: Annotated[list[str] | None, Form()] = None,
        timestamp_granularities_bracketed: Annotated[
            list[str] | None, Form(alias="timestamp_granularities[]")
        ] = None,
        diarization: Annotated[bool, Form()] = False,
        diarize: Annotated[bool, Form()] = False,
        task: Annotated[str, Form()] = "transcribe",
        translation: Annotated[bool, Form()] = False,
        prompt: Annotated[str | None, Form()] = None,
        stream: Annotated[bool, Form()] = False,
        target_language: Annotated[str | None, Form()] = None,
        alignment: Annotated[bool, Form()] = False,
        refinement: Annotated[bool, Form()] = False,
        vocal_isolation: Annotated[bool, Form()] = False,
        dictation: Annotated[bool, Form()] = False,
        language_detection: Annotated[bool, Form()] = False,
        adapter_options: Annotated[str | None, Form()] = None,
    ) -> Response:
        settings = get_settings(request)
        resolved_model = resolve_model_reference(get_registry(request), model)
        request.state.model_id = resolved_model.id
        ensure_model_allowed(principal, resolved_model)

        requested_format = validate_response_format(response_format)
        temperature_value = parse_temperature(temperature)
        if stream:
            raise unsupported_streaming_error()

        effective = await get_capability_resolver(request).resolve(resolved_model)
        language_hint = validate_language_hint(
            resolved_model,
            language,
            languages=effective.languages,
            languages_restricted=effective.languages_restricted,
        )
        requested_granularities = [
            *(timestamp_granularities or []),
            *(timestamp_granularities_bracketed or []),
        ]
        validate_requested_capabilities(
            resolved_model,
            timestamp_granularities=requested_granularities,
            diarization=diarization,
            diarize=diarize,
            task=task,
            translation=translation,
            prompt=prompt,
            stream=stream,
            target_language=target_language,
            alignment=alignment,
            refinement=refinement,
            vocal_isolation=vocal_isolation,
            dictation=dictation,
            language_detection=language_detection,
            language=language_hint,
            capabilities=effective.capabilities,
            languages=effective.languages,
        )
        adapter_options_value = parse_adapter_options(adapter_options)

        limits = settings.gateway.limits
        job_manager = get_job_manager(request)
        request_store = get_request_store(request)
        audit_service = get_audit_service(request)
        metrics = get_metrics(request)
        request_id = get_request_id(request)
        now = job_manager.now
        retention_seconds = settings.gateway.jobs.retention_seconds
        request_store.create_request(
            request_id=request_id,
            owner=principal.label,
            owner_key_id=principal.key_id,
            model=resolved_model.id,
            response_format=requested_format,
            created_at=now(),
        )
        audit_service.record(
            actor_label=principal.label,
            action="requests.create",
            target=request_id,
            outcome="success",
            detail={
                "model": resolved_model.id,
                "response_format": requested_format,
            },
        )

        work_directory = settings.state_directory / "requests" / uuid.uuid4().hex
        upload_path = work_directory / f"upload{safe_suffix(file.filename)}"
        normalized_path = work_directory / "normalized.wav"
        chunks_directory = work_directory / "chunks"
        job_manager.register_request_directory(work_directory)

        def settle_cancelled() -> None:
            current = request_store.get_request(request_id)
            if current is None:
                return
            if current.status in {
                RequestStatus(value) for value in REQUEST_TERMINAL_STATUSES
            }:
                return
            _updated, transitioned = request_store.settle_cancelled(
                request_id,
                now=now(),
                retention_seconds=retention_seconds,
            )
            if transitioned and metrics is not None:
                metrics.record_sync_request(resolved_model.id, "cancelled")

        def record_failure(exc: ApiError) -> None:
            current = request_store.get_request(request_id)
            if current is None:
                return
            if current.cancel_requested or current.status is RequestStatus.CANCELLED:
                settle_cancelled()
                return
            if current.status in {
                RequestStatus(value) for value in REQUEST_TERMINAL_STATUSES
            }:
                return
            _updated, transitioned = request_store.fail_request(
                request_id,
                now=now(),
                retention_seconds=retention_seconds,
                error_code=exc.code or f"http_{exc.status_code}",
                error_message=exc.message,
            )
            if transitioned:
                if metrics is not None:
                    metrics.record_sync_request(resolved_model.id, "failed")
                audit_service.record(
                    actor_label=principal.label,
                    action="requests.fail",
                    target=request_id,
                    outcome="failure",
                    detail={
                        "model": resolved_model.id,
                        "error": exc.code,
                    },
                )

        try:
            try:
                work_directory.mkdir(parents=True)
                await save_upload(file, upload_path, limits.max_upload_bytes)
                duration_seconds = await prepare_audio(
                    upload_path,
                    normalized_path,
                    sync_max_duration_seconds=limits.sync_max_duration_seconds,
                )
                audio_chunks = await asyncio.to_thread(
                    build_chunks,
                    normalized_path,
                    chunks_directory,
                    get_vad_detector(request),
                    chunk_max_seconds=resolved_model.chunk_max_seconds,
                )
                if audio_chunks:
                    duration_seconds = max(duration_seconds, audio_chunks[-1].end)

                segments: list[Segment] = []
                language_value = language_hint
                if audio_chunks:
                    if resolved_model.path is None:
                        raise ApiError(
                            500,
                            "The selected model has no configured path.",
                            error_type="server_error",
                            code="model_misconfigured",
                        )
                    current_before = request_store.get_request(request_id)
                    if current_before is not None and (
                        current_before.cancel_requested
                        or current_before.status is RequestStatus.CANCELLED
                    ):
                        settle_cancelled()
                        raise request_cancelled_error()
                    worker_request = WorkerTranscribeRequest(
                        request_id=request_id,
                        model=WorkerModel(
                            id=resolved_model.id,
                            path=str(resolved_model.path),
                        ),
                        chunks=[
                            WorkerChunk(
                                id=chunk.id,
                                path=str(chunk.path),
                                start=chunk.start,
                                end=chunk.end,
                            )
                            for chunk in audio_chunks
                        ],
                        options=WorkerTranscribeOptions(
                            language=language_hint,
                            prompt=(
                                prompt
                                if prompt is not None and prompt.strip()
                                else None
                            ),
                            temperature=temperature_value,
                            adapter_options=adapter_options_value,
                        ),
                    )
                    router = get_worker_router(request)

                    def record_worker_route(route: WorkerRoute) -> None:
                        request.state.worker_id = route.worker_id

                    operation = _TrackedWorkerOperation(
                        WorkerCall(
                            router=router,
                            client=get_worker_client(request),
                            model=resolved_model,
                            request=worker_request,
                            request_id=request_id,
                            on_route=record_worker_route,
                            metrics=getattr(request.app.state, "metrics", None),
                        ),
                        on_prepare=lambda: request_store.mark_running(
                            request_id, now=now()
                        ),
                    )
                    try:
                        result = await get_schedulers(request).for_model(
                            resolved_model.id
                        ).run_sync(
                            operation,
                            timeout=settings.gateway.limits.sync_max_wait_seconds,
                            request_id=request_id,
                        )
                        if metrics is not None:
                            metrics.record_chunks_processed(
                                resolved_model.id, len(result.chunks)
                            )
                    except SyncWaitTimeout:
                        logger.warning(
                            "worker.sync_wait_timeout",
                            extra={
                                "event": "worker.sync_wait_timeout",
                                "request_id": request_id,
                                "model_id": resolved_model.id,
                            },
                        )
                        raise ApiError(
                            503,
                            f"The synchronous request for model {resolved_model.id!r} "
                            "waited too long for the worker. Retry later or use the "
                            "asynchronous jobs API.",
                            error_type="server_error",
                            code="sync_wait_timeout",
                            headers={"Retry-After": "5"},
                        ) from None
                    except WorkerStartupFailed as exc:
                        logger.warning(
                            "worker.acquire_failed",
                            extra={
                                "event": "worker.acquire_failed",
                                "request_id": request_id,
                                "model_id": resolved_model.id,
                                "error_code": exc.code,
                                "error": exc.message,
                            },
                        )
                        raise ApiError(
                            503,
                            f"The transcription worker for model {resolved_model.id!r} "
                            f"could not be started: {exc.message}",
                            error_type="server_error",
                            code=exc.code,
                            headers={"Retry-After": str(exc.retry_after)},
                        ) from None
                    except SupervisorUnavailable as exc:
                        logger.warning(
                            "worker.acquire_failed",
                            extra={
                                "event": "worker.acquire_failed",
                                "request_id": request_id,
                                "model_id": resolved_model.id,
                                "error_code": "worker_unavailable",
                                "error": str(exc),
                            },
                        )
                        raise ApiError(
                            503,
                            "The worker control plane is unavailable. Retry the request.",
                            error_type="server_error",
                            code="worker_unavailable",
                            headers={"Retry-After": "5"},
                        ) from None
                    except WorkerError as exc:
                        logger.warning(
                            "worker.transcription_failed",
                            extra={
                                "event": "worker.transcription_failed",
                                "request_id": request_id,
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

                    language_value = (
                        result.language
                        or next(
                            (
                                chunk_result.language
                                for chunk_result in result.chunks
                                if chunk_result.language
                            ),
                            None,
                        )
                        or language_hint
                    )
                    for audio_chunk, chunk_result in zip(
                        audio_chunks, result.chunks, strict=True
                    ):
                        segment_text = chunk_result.text.strip()
                        if segment_text:
                            segments.append(
                                Segment(
                                    start=audio_chunk.start,
                                    end=audio_chunk.end,
                                    text=segment_text,
                                )
                            )

                text = " ".join(segment.text for segment in segments)
                requested_task = task.strip().lower() or "transcribe"
                if (
                    audio_chunks
                    and requested_format in SEGMENT_RESPONSE_FORMATS
                    and not segments
                ):
                    raise ApiError(
                        422,
                        "The transcription worker returned no usable segment text; "
                        f"response_format {requested_format!r} requires segments.",
                        code="segments_unavailable",
                        param="response_format",
                    )
                response: Response
                if requested_format == "text":
                    response = PlainTextResponse(text)
                elif requested_format == "json":
                    response = JSONResponse({"text": text})
                elif requested_format == "verbose_json":
                    response = JSONResponse(
                        {
                            "task": requested_task,
                            "language": language_value,
                            "duration": duration_seconds,
                            "text": text,
                            "segments": [
                                segment_payload(
                                    segment,
                                    index=index,
                                    temperature=temperature_value,
                                )
                                for index, segment in enumerate(segments)
                            ],
                        }
                    )
                elif requested_format == "srt":
                    response = PlainTextResponse(render_srt(segments))
                else:
                    response = PlainTextResponse(render_vtt(segments))

                current = request_store.get_request(request_id)
                if current is not None and (
                    current.cancel_requested
                    or current.status is RequestStatus.CANCELLED
                ):
                    settle_cancelled()
                    raise request_cancelled_error()
                if current is not None and current.status not in {
                    RequestStatus(value) for value in REQUEST_TERMINAL_STATUSES
                }:
                    updated, transitioned = request_store.complete_request(
                        request_id,
                        now=now(),
                        retention_seconds=retention_seconds,
                        duration_seconds=duration_seconds,
                        language=language_value,
                    )
                    if transitioned:
                        if metrics is not None:
                            metrics.record_sync_request(resolved_model.id, "succeeded")
                        audit_service.record(
                            actor_label=principal.label,
                            action="requests.complete",
                            target=request_id,
                            outcome="success",
                            detail={
                                "model": resolved_model.id,
                                "response_format": requested_format,
                            },
                        )
                    elif updated is not None and updated.status is RequestStatus.CANCELLED:
                        raise request_cancelled_error()
                return response
            except SyncRequestCancelled:
                settle_cancelled()
                raise request_cancelled_error() from None
            except ApiError as exc:
                current = request_store.get_request(request_id)
                if current is not None and (
                    current.cancel_requested
                    or current.status is RequestStatus.CANCELLED
                ):
                    settle_cancelled()
                    raise request_cancelled_error() from None
                record_failure(exc)
                raise
            except Exception:
                current = request_store.get_request(request_id)
                if current is not None:
                    if current.cancel_requested or current.status is RequestStatus.CANCELLED:
                        settle_cancelled()
                    elif current.status not in {
                        RequestStatus(value) for value in REQUEST_TERMINAL_STATUSES
                    }:
                        _updated, transitioned = request_store.fail_request(
                            request_id,
                            now=now(),
                            retention_seconds=retention_seconds,
                            error_code="internal_error",
                            error_message="Internal server error.",
                        )
                        if transitioned:
                            if metrics is not None:
                                metrics.record_sync_request(
                                    resolved_model.id, "failed"
                                )
                            audit_service.record(
                                actor_label=principal.label,
                                action="requests.fail",
                                target=request_id,
                                outcome="failure",
                                detail={
                                    "model": resolved_model.id,
                                    "error": "internal_error",
                                },
                            )
                raise
        finally:
            try:
                await file.close()
            finally:
                job_manager.unregister_request_directory(work_directory)
                shutil.rmtree(work_directory, ignore_errors=True)

    register_job_routes(v1)
    register_request_routes(v1)
    app.include_router(v1)

    @app.websocket("/v1/audio/stream")
    async def audio_stream(websocket: WebSocket) -> None:
        await stream_transcription(websocket)

    register_admin_routes(app)
    register_admin_ui(app)
    return app
