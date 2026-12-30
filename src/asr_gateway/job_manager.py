"""Durable async job processing, cancellation, and retention cleanup."""

from __future__ import annotations

import asyncio
import contextlib
import functools
import logging
import shutil
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar

from asr_contracts import (
    WorkerChunk,
    WorkerModel,
    WorkerTranscribeOptions,
    WorkerTranscribeRequest,
    WorkerTranscribeResponse,
)
from asr_contracts.http import MAX_REQUEST_ID_LENGTH
from asr_gateway.audio import AudioProbeError, probe_duration
from asr_gateway.chunking import build_chunks
from asr_gateway.config import Settings
from asr_gateway.errors import ApiError
from asr_gateway.formats import Segment, render_srt, render_vtt, segment_payload
from asr_gateway.ingest import prepare_job_audio
from asr_gateway.job_store import (
    TERMINAL_STATUSES,
    ChunkPlanEntry,
    InvalidJobTransition,
    JobChunkRecord,
    JobNotFoundError,
    JobRecord,
    JobStatus,
    JobStore,
)
from asr_gateway.manifest import ModelEntry, ModelRegistry
from asr_gateway.metrics import Metrics
from asr_gateway.observability import RecentErrorStore
from asr_gateway.request_store import RequestStore
from asr_gateway.scheduler import (
    ModelScheduler,
    SchedulerCancelled,
    SchedulerRegistry,
)
from asr_gateway.supervisor_client import SupervisorUnavailable, WorkerStartupFailed
from asr_gateway.vad import VoiceActivityDetector
from asr_gateway.worker_call import WorkerCall
from asr_gateway.worker_client import WorkerClient, WorkerError
from asr_gateway.worker_router import WorkerRouter
from asr_logging import redact_text

logger = logging.getLogger("asr_gateway.jobs")
ChunkOutcome = Literal["ok", "cancelled", "failed", "deleted"]
MAX_CHUNK_RETRIES = 1
T = TypeVar("T")


@dataclass(frozen=True)
class ChunkFailure:
    code: str
    message: str
    retryable: bool


def _chunk_request_id(
    job: JobRecord, chunk: JobChunkRecord, attempts: int
) -> str:
    """Derive a unique worker request ID that retains the originating request ID."""

    base = f"{job.id}-{chunk.chunk_id}-{attempts}"
    if not job.request_id:
        return base
    combined = f"{base}-{job.request_id}"
    if len(combined) <= MAX_REQUEST_ID_LENGTH:
        return combined
    available = MAX_REQUEST_ID_LENGTH - len(base) - 1
    if available > 0:
        return f"{base}-{job.request_id[:available]}"
    return base[:MAX_REQUEST_ID_LENGTH]


class _JobControl:
    """Per-job cancellation flag and accounting for in-flight thread work."""

    def __init__(self) -> None:
        self._cancel_event = threading.Event()
        self._idle = asyncio.Event()
        self._idle.set()
        self._active_blocking = 0

    def cancel(self) -> None:
        self._cancel_event.set()

    def is_cancelled(self) -> bool:
        return self._cancel_event.is_set()

    @property
    def idle(self) -> bool:
        return self._active_blocking == 0

    def begin_blocking(self) -> None:
        self._active_blocking += 1
        self._idle.clear()

    def end_blocking(self) -> None:
        if self._active_blocking == 0:
            return
        self._active_blocking -= 1
        if self._active_blocking == 0:
            self._idle.set()

    async def wait_idle(self) -> None:
        await self._idle.wait()


def _consume_task_result(task: asyncio.Future[Any]) -> None:
    with contextlib.suppress(asyncio.CancelledError):
        task.exception()


def job_work_directory(state_directory: Path, job_id: str) -> Path:
    return state_directory / "jobs" / job_id


class JobManager:
    """Processes durable async jobs within per-model scheduler limits."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: JobStore,
        registry: ModelRegistry,
        vad_detector: VoiceActivityDetector,
        worker_router: WorkerRouter,
        worker_client: WorkerClient,
        clock: Callable[[], float],
        schedulers: SchedulerRegistry,
        metrics: Metrics | None = None,
        recent_errors: RecentErrorStore | None = None,
        request_store: RequestStore | None = None,
    ) -> None:
        self._settings = settings
        self._store = store
        self._registry = registry
        self._vad_detector = vad_detector
        self._worker_router = worker_router
        self._worker_client = worker_client
        self._clock = clock
        self._schedulers = schedulers
        self._metrics = metrics
        self._recent_errors = recent_errors
        self._request_store = request_store
        self._jobs_root = settings.state_directory / "jobs"
        self._requests_root = settings.state_directory / "requests"
        self._wake = asyncio.Event()
        self._loop_task: asyncio.Task[None] | None = None
        self._cleanup_task: asyncio.Task[None] | None = None
        self._active_job_tasks: dict[str, asyncio.Task[None]] = {}
        self._job_controls: dict[str, _JobControl] = {}
        self._stopping = False
        self._pending_job_ids: set[str] = set()
        self._active_request_dirs: set[Path] = set()

    def protect_pending_job(self, job_id: str) -> None:
        self._pending_job_ids.add(job_id)

    def unprotect_pending_job(self, job_id: str) -> None:
        self._pending_job_ids.discard(job_id)

    def register_request_directory(self, directory: Path) -> None:
        self._active_request_dirs.add(directory)

    def unregister_request_directory(self, directory: Path) -> None:
        self._active_request_dirs.discard(directory)

    def discard_job_directory(self, job_id: str) -> None:
        shutil.rmtree(
            job_work_directory(self._settings.state_directory, job_id),
            ignore_errors=True,
        )

    async def abort_job(self, job_id: str) -> None:
        """Cancel an active processing task, including its in-flight worker call."""

        task = self._active_job_tasks.get(job_id)
        control = self._job_controls.get(job_id)
        scheduler = self._scheduler_for_job(job_id)
        if scheduler is not None:
            scheduler.cancel_job(job_id)
        if control is not None:
            control.cancel()
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if control is not None:
            await control.wait_idle()
            if self._job_controls.get(job_id) is control:
                self._job_controls.pop(job_id, None)
        if scheduler is not None:
            scheduler.release_job(job_id)

    def on_job_cancelled(self, job_id: str, *, queued: bool) -> None:
        """Stop scheduled work for a cancelled job and release queued capacity."""

        scheduler = self._scheduler_for_job(job_id)
        if scheduler is not None:
            scheduler.cancel_job(job_id)
            if queued:
                scheduler.release_job(job_id)
        self._wake.set()

    def _scheduler_for_job(self, job_id: str) -> ModelScheduler | None:
        if not self._store.exists():
            return None
        record = self._store.get_job(job_id)
        if record is None:
            return None
        return self._schedulers.get(record.model)

    async def _run_blocking(
        self,
        control: _JobControl,
        func: Callable[..., T],
        *args: Any,
        **kwargs: Any,
    ) -> T:
        """Run blocking work in a thread, remaining cancellable and awaitable."""

        control.begin_blocking()
        task: asyncio.Task[T] = asyncio.create_task(
            asyncio.to_thread(func, *args, **kwargs)
        )
        task.add_done_callback(lambda _finished: control.end_blocking())
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.add_done_callback(_consume_task_result)
            raise

    def notify(self) -> None:
        self._wake.set()

    def now(self) -> float:
        return self._now()

    async def start(self) -> None:
        if self._loop_task is not None:
            return
        self._stopping = False
        now = self._now()
        if self._store.exists():
            self._store.ensure_connection()
            self._store.recover_interrupted_jobs(now)
            self._adopt_persisted_jobs()
            await self.cleanup_once()
        else:
            self._cleanup_orphans()
        self._loop_task = asyncio.create_task(self._run_loop(), name="asr-gateway-jobs")
        self._cleanup_task = asyncio.create_task(
            self._run_cleanup(), name="asr-gateway-job-cleanup"
        )

    def _adopt_persisted_jobs(self) -> None:
        for job_id in self._active_job_ids():
            scheduler = self._scheduler_for_job(job_id)
            if scheduler is not None:
                scheduler.adopt_async_job(job_id)

    async def stop(self) -> None:
        self._stopping = True
        self._wake.set()
        controls = list(self._job_controls.values())
        for control in controls:
            control.cancel()
        tasks = [
            task
            for task in (
                self._loop_task,
                self._cleanup_task,
                *self._active_job_tasks.values(),
            )
            if task is not None
        ]
        for task in tasks:
            task.cancel()
        for task in tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        for control in controls:
            await control.wait_idle()
        self._job_controls.clear()
        self._active_job_tasks.clear()
        self._loop_task = None
        self._cleanup_task = None

    async def cleanup_once(self) -> None:
        now = self._now()
        if self._store.exists():
            expired = self._store.delete_expired(
                now,
                retention_seconds=self._settings.gateway.jobs.retention_seconds,
            )
            for job_id in expired:
                self.discard_job_directory(job_id)
        if self._request_store is not None:
            self._request_store.delete_expired(now)
        self._cleanup_orphans()

    def _now(self) -> float:
        return float(self._clock())

    async def _run_cleanup(self) -> None:
        interval = self._settings.gateway.jobs.cleanup_interval_seconds
        while not self._stopping:
            await asyncio.sleep(interval)
            try:
                await self.cleanup_once()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "job.cleanup.task_failed",
                    extra={"event": "job.cleanup.task_failed"},
                )

    async def _run_loop(self) -> None:
        while not self._stopping:
            try:
                launched = False
                for job_id, record, model_scheduler in self._queued_candidates():
                    if self._stopping:
                        break
                    if record is None:
                        continue
                    if model_scheduler is not None and not model_scheduler.try_acquire_active_job(
                        job_id
                    ):
                        continue
                    claimed = self._store.claim_job(job_id, self._now())
                    if claimed is None:
                        if model_scheduler is not None:
                            model_scheduler.release_active_job(job_id)
                        continue
                    control = _JobControl()
                    self._job_controls[claimed.id] = control
                    task = asyncio.create_task(
                        self._run_job_task(claimed, control),
                        name=f"asr-gateway-job-{claimed.id}",
                    )
                    self._active_job_tasks[claimed.id] = task
                    task.add_done_callback(
                        functools.partial(
                            self._job_task_done, claimed.id, control=control
                        )
                    )
                    launched = True
                if not launched:
                    self._wake.clear()
                    if not self._has_claimable_queued_job():
                        await self._wake.wait()
            except asyncio.CancelledError:
                raise
            except Exception:
                logger.exception(
                    "job.worker_loop_failed",
                    extra={"event": "job.worker_loop_failed"},
                )
                await asyncio.sleep(0.1)

    def _has_claimable_queued_job(self) -> bool:
        for job_id, record, scheduler in self._queued_candidates():
            if record is None or scheduler is None:
                return True
            if scheduler.has_active_capacity(job_id):
                return True
        return False

    def _queued_candidates(
        self,
    ) -> Iterator[tuple[str, JobRecord | None, ModelScheduler | None]]:
        if not self._store.exists():
            return
        for job_id in self._store.queued_job_ids():
            record = self._store.get_job(job_id)
            scheduler = (
                self._schedulers.get(record.model) if record is not None else None
            )
            yield job_id, record, scheduler

    async def _run_job_task(self, job: JobRecord, control: _JobControl) -> None:
        try:
            await self._process_job(job, control)
        finally:
            scheduler = self._schedulers.get(job.model)
            if scheduler is not None:
                scheduler.release_job(job.id)

    def _job_task_done(
        self,
        job_id: str,
        task: asyncio.Task[None],
        control: _JobControl,
    ) -> None:
        _consume_task_result(task)
        if self._active_job_tasks.get(job_id) is task:
            self._active_job_tasks.pop(job_id, None)
        if control.idle and self._job_controls.get(job_id) is control:
            self._job_controls.pop(job_id, None)
        self._wake.set()

    def _active_job_ids(self) -> set[str]:
        if not self._store.exists():
            return set()
        return self._store.active_job_ids()

    def _cleanup_orphans(self) -> None:
        protected_jobs = self._active_job_ids() | self._pending_job_ids
        self._cleanup_directory(self._jobs_root, protected_jobs)
        protected_requests = {path.name for path in self._active_request_dirs}
        self._cleanup_directory(self._requests_root, protected_requests)

    def _cleanup_directory(self, root: Path, keep_names: set[str]) -> None:
        if not root.is_dir():
            return
        for entry in root.iterdir():
            if entry.name in keep_names:
                continue
            try:
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(
                    "job.cleanup.failed",
                    extra={
                        "event": "job.cleanup.failed",
                        "path": str(entry),
                        "error": str(exc),
                    },
                )

    async def _process_job(self, job: JobRecord, control: _JobControl) -> None:
        job_id = job.id
        model_scheduler: ModelScheduler | None = None
        try:
            model = self._registry.resolve_for_processing(job.model)
            if model is None:
                await self._fail_job(
                    job_id,
                    "model_not_found",
                    f"The model {job.model!r} does not exist or is not enabled.",
                )
                return
            if model.path is None:
                await self._fail_job(
                    job_id,
                    "model_misconfigured",
                    "The selected model has no configured path.",
                )
                return
            parent_model = model
            model_scheduler = self._schedulers.get(model.id)
            if model_scheduler is None:
                await self._fail_job(
                    job_id,
                    "model_not_found",
                    f"The model {job.model!r} does not have a scheduler.",
                )
                return
            current = self._store.get_job(job_id)
            if current is None:
                return
            if current.status in TERMINAL_STATUSES:
                return
            model_scheduler.reserve_async_job(job_id, enforce_limit=False)
            if current.cancel_requested:
                await self._cancel_job(job_id)
                return

            normalized_path = self._normalized_path_for(current, job_id)
            duration: float | None
            if normalized_path is None:
                prepared = await self._prepare_normalized_audio(current, control)
                if prepared is None:
                    return
                normalized_path, duration = prepared
            else:
                duration = current.duration_seconds
                if duration is None:
                    duration = await self._probe_normalized(
                        normalized_path, control
                    )
                    if not self._store.set_normalized_audio(
                        job_id, str(normalized_path), duration, self._now()
                    ):
                        return
            assert duration is not None

            current = self._store.get_job(job_id)
            if current is None:
                return
            if current.cancel_requested:
                await self._cancel_job(job_id)
                return

            chunks = self._store.get_chunks(job_id)
            if not chunks:
                planned_chunks = await self._plan_chunks(
                    job_id,
                    normalized_path,
                    parent_model,
                    duration,
                    control,
                )
                if planned_chunks is None:
                    return
                if not planned_chunks:
                    success_job = self._store.get_job(job_id)
                    if success_job is None:
                        return
                    if success_job.cancel_requested:
                        await self._cancel_job(job_id)
                        return
                    await self._complete_success(
                        success_job, parent_model, duration, []
                    )
                    return
                chunks = planned_chunks

            pending_chunks = [chunk for chunk in chunks if not chunk.completed]
            if pending_chunks:
                await model_scheduler.acquire_active_job(job_id)
                current = self._store.get_job(job_id)
                if current is None:
                    return
                if current.cancel_requested:
                    await self._cancel_job(job_id)
                    return
                for chunk in pending_chunks:
                    outcome = await self._process_chunk(
                        current, parent_model, chunk
                    )
                    if outcome != "ok":
                        return

            final_job = self._store.get_job(job_id)
            if final_job is None:
                return
            if final_job.cancel_requested:
                await self._cancel_job(job_id)
                return
            final_chunks = self._store.get_chunks(job_id)
            final_duration = duration or 0.0
            if final_chunks:
                final_duration = max(final_duration, final_chunks[-1].end)
            await self._complete_success(
                final_job, parent_model, final_duration, final_chunks
            )
        except asyncio.CancelledError:
            raise
        except SchedulerCancelled:
            current = self._store.get_job(job_id)
            if current is not None and current.status not in TERMINAL_STATUSES:
                await self._cancel_job(job_id)
            return
        except ApiError as exc:
            await self._fail_job(
                job_id, exc.code or "invalid_audio", exc.message
            )
        except JobNotFoundError:
            return
        except Exception:
            logger.exception(
                "job.processing_failed",
                extra={
                    "event": "job.processing_failed",
                    "job_id": job_id,
                    "model_id": job.model,
                    "request_id": job.request_id,
                },
            )
            await self._fail_job(
                job_id, "processing_failed", "The job could not be processed."
            )
        finally:
            self._cleanup_if_terminal(job_id)

    def _normalized_path_for(self, job: JobRecord, job_id: str) -> Path | None:
        if job.normalized_path:
            path = Path(job.normalized_path)
            if path.is_file():
                return path
        fallback = (
            job_work_directory(self._settings.state_directory, job_id)
            / "normalized.wav"
        )
        upload_path = Path(job.upload_path) if job.upload_path else None
        if fallback.is_file() and (
            upload_path is None or not upload_path.is_file()
        ):
            return fallback
        return None

    async def _prepare_normalized_audio(
        self, job: JobRecord, control: _JobControl
    ) -> tuple[Path, float] | None:
        job_id = job.id
        work_dir = job_work_directory(self._settings.state_directory, job_id)
        normalized_path = work_dir / "normalized.wav"
        upload_path = Path(job.upload_path) if job.upload_path else None

        async def run_blocking(
            func: Callable[..., Any], *args: Any, **kwargs: Any
        ) -> Any:
            return await self._run_blocking(control, func, *args, **kwargs)

        if upload_path is None or not upload_path.is_file():
            if not normalized_path.is_file():
                raise ApiError(
                    422,
                    "The job audio is missing from temporary storage.",
                    code="invalid_audio",
                    param="file",
                )
            duration = await self._probe_normalized(normalized_path, control)
        else:
            duration = await prepare_job_audio(
                upload_path,
                normalized_path,
                max_duration_seconds=self._settings.gateway.limits.max_duration_seconds,
                param="file",
                should_cancel=control.is_cancelled,
                run_blocking=run_blocking,
            )
        if not self._store.set_normalized_audio(
            job_id, str(normalized_path), duration, self._now()
        ):
            return None
        if upload_path is not None:
            upload_path.unlink(missing_ok=True)
        return normalized_path, duration

    async def _probe_normalized(
        self, path: Path, control: _JobControl
    ) -> float:
        try:
            return await self._run_blocking(
                control,
                probe_duration,
                path,
                should_cancel=control.is_cancelled,
            )
        except AudioProbeError:
            raise ApiError(
                422,
                "The job audio could not be read.",
                code="invalid_audio",
                param="file",
            ) from None

    async def _plan_chunks(
        self,
        job_id: str,
        normalized_path: Path,
        model: ModelEntry,
        duration: float,
        control: _JobControl,
    ) -> list[JobChunkRecord] | None:
        if model.path is None:
            raise ApiError(
                500,
                "The selected model has no configured path.",
                error_type="server_error",
                code="model_misconfigured",
            )
        work_dir = job_work_directory(self._settings.state_directory, job_id)
        audio_chunks = await self._run_blocking(
            control,
            build_chunks,
            normalized_path,
            work_dir / "chunks",
            self._vad_detector,
            chunk_max_seconds=model.chunk_max_seconds,
            should_cancel=control.is_cancelled,
        )
        if not audio_chunks:
            return []
        plan = [
            ChunkPlanEntry(
                chunk_id=chunk.id,
                path=str(chunk.path),
                start=chunk.start,
                end=chunk.end,
            )
            for chunk in audio_chunks
        ]
        return self._store.save_chunk_plan(
            job_id,
            plan,
            normalized_path=str(normalized_path),
            duration_seconds=duration,
            now=self._now(),
        )

    async def _process_chunk(
        self, job: JobRecord, model: ModelEntry, chunk: JobChunkRecord
    ) -> ChunkOutcome:
        if model.path is None:
            await self._fail_job(
                job.id,
                "model_misconfigured",
                "The selected model has no configured path.",
            )
            return "failed"
        failures = chunk.retryable_failures
        while True:
            current = self._store.get_job(job.id)
            if current is None:
                return "deleted"
            if current.cancel_requested:
                await self._cancel_job(job.id)
                return "cancelled"
            if failures > MAX_CHUNK_RETRIES:
                if self._metrics is not None:
                    self._metrics.record_chunk_failure(model.id)
                await self._fail_job(
                    job.id,
                    "worker_failure",
                    "The transcription worker failed after the retry limit was reached.",
                )
                return "failed"
            try:
                attempts = self._store.increment_chunk_attempt(
                    job.id, chunk.ordinal, self._now()
                )
            except JobNotFoundError:
                return "deleted"
            request_id = _chunk_request_id(job, chunk, attempts)
            request = WorkerTranscribeRequest(
                request_id=request_id,
                model=WorkerModel(id=model.id, path=str(model.path)),
                chunks=[
                    WorkerChunk(
                        id=chunk.chunk_id,
                        path=chunk.path,
                        start=chunk.start,
                        end=chunk.end,
                    )
                ],
                options=WorkerTranscribeOptions(
                    language=job.language,
                    prompt=(
                        job.prompt
                        if job.prompt is not None and job.prompt.strip()
                        else None
                    ),
                    temperature=job.temperature,
                    adapter_options=job.adapter_options,
                ),
            )
            chunk_started = time.perf_counter()
            try:
                result = await self._call_worker(job.id, model, request, request_id)
            except asyncio.CancelledError:
                raise
            except SchedulerCancelled:
                raise
            except (WorkerStartupFailed, SupervisorUnavailable, WorkerError) as exc:
                failure = _classify_failure(exc)
            except Exception:
                logger.exception(
                    "job.chunk.failed",
                    extra={
                        "event": "job.chunk.failed",
                        "job_id": job.id,
                        "model_id": model.id,
                        "request_id": request_id,
                        "chunk_index": chunk.ordinal,
                        "attempt": attempts,
                    },
                )
                failure = ChunkFailure(
                    "worker_unavailable",
                    "The transcription worker failed.",
                    True,
                )
            else:
                chunk_result = result.chunks[0]
                if not self._store.complete_chunk(
                    job.id,
                    chunk.ordinal,
                    text=chunk_result.text,
                    language=result.language or chunk_result.language,
                    now=self._now(),
                ):
                    return "deleted"
                if self._metrics is not None:
                    self._metrics.record_chunks_processed(model.id, 1)
                logger.info(
                    "job.chunk.completed",
                    extra={
                        "event": "job.chunk.completed",
                        "job_id": job.id,
                        "model_id": model.id,
                        "request_id": request_id,
                        "chunk_index": chunk.ordinal,
                        "attempt": attempts,
                        "duration_ms": round(
                            (time.perf_counter() - chunk_started) * 1000, 3
                        ),
                    },
                )
                return "ok"

            latest = self._store.get_job(job.id)
            if latest is None:
                return "deleted"
            if latest.cancel_requested:
                await self._cancel_job(job.id)
                return "cancelled"
            if failure.retryable:
                try:
                    failures = self._store.increment_chunk_failure(
                        job.id, chunk.ordinal, self._now()
                    )
                except JobNotFoundError:
                    return "deleted"
                if failures <= MAX_CHUNK_RETRIES:
                    if self._metrics is not None:
                        self._metrics.record_chunk_retry(model.id)
                    logger.warning(
                        "job.chunk.retrying",
                        extra={
                            "event": "job.chunk.retrying",
                            "job_id": job.id,
                            "model_id": model.id,
                            "request_id": request_id,
                            "chunk_index": chunk.ordinal,
                            "attempt": attempts,
                            "error_code": failure.code,
                        },
                    )
                    continue
            if self._metrics is not None:
                self._metrics.record_chunk_failure(model.id)
            await self._fail_job(
                job.id,
                failure.code,
                failure.message,
                request_id=request_id,
            )
            return "failed"

    async def _call_worker(
        self,
        job_id: str,
        model: ModelEntry,
        request: WorkerTranscribeRequest,
        request_id: str,
    ) -> WorkerTranscribeResponse:
        operation = WorkerCall(
            router=self._worker_router,
            client=self._worker_client,
            model=model,
            request=request,
            request_id=request_id,
            metrics=self._metrics,
        )
        return await self._schedulers.for_model(model.id).run_async_chunk(
            job_id, operation
        )

    async def _complete_success(
        self,
        job: JobRecord,
        model: ModelEntry,
        duration_seconds: float,
        chunks: list[JobChunkRecord],
    ) -> None:
        segments: list[Segment] = []
        for chunk in chunks:
            text = (chunk.text or "").strip()
            if text:
                segments.append(
                    Segment(start=chunk.start, end=chunk.end, text=text)
                )
        language = next(
            (chunk.language for chunk in chunks if chunk.language is not None),
            None,
        ) or job.language
        text = " ".join(segment.text for segment in segments)
        result: dict[str, Any] = {
            "task": job.task,
            "language": language,
            "duration": duration_seconds,
            "duration_seconds": duration_seconds,
            "text": text,
            "segments": [
                segment_payload(
                    segment,
                    index=index,
                    temperature=job.temperature,
                )
                for index, segment in enumerate(segments)
            ],
            "model": model.id,
            "chunk_count": len(chunks),
            "response_format": job.response_format,
        }
        if job.response_format == "srt":
            result["srt"] = render_srt(segments)
        elif job.response_format == "vtt":
            result["vtt"] = render_vtt(segments)
        now = self._now()
        finished = await self._finish_job(
            job.id,
            JobStatus.SUCCEEDED,
            now=now,
            result=result,
        )
        if finished:
            logger.info(
                "job.succeeded",
                extra={
                    "event": "job.succeeded",
                    "job_id": job.id,
                    "model_id": model.id,
                    "request_id": job.request_id,
                    "audio_duration_ms": round(duration_seconds * 1000, 3),
                },
            )

    async def _fail_job(
        self,
        job_id: str,
        code: str,
        message: str,
        *,
        request_id: str | None = None,
    ) -> None:
        current = self._store.get_job(job_id)
        if current is None:
            self.discard_job_directory(job_id)
            return
        if current.status in TERMINAL_STATUSES:
            self.discard_job_directory(job_id)
            return
        if current.cancel_requested:
            await self._cancel_job(job_id)
            return
        message = redact_text(message)
        now = self._now()
        finished = await self._finish_job(
            job_id,
            JobStatus.FAILED,
            now=now,
            error_code=code,
            error_message=message,
        )
        if finished:
            effective_request_id = current.request_id or request_id
            if self._metrics is not None:
                self._metrics.record_job_failure(current.model)
            if self._recent_errors is not None:
                self._recent_errors.add(
                    code=code,
                    message=message,
                    model_id=current.model,
                    job_id=job_id,
                    request_id=effective_request_id,
                )
            started_at = current.started_at or current.created_at
            logger.warning(
                "job.failed",
                extra={
                    "event": "job.failed",
                    "job_id": job_id,
                    "model_id": current.model,
                    "request_id": effective_request_id,
                    "error_code": code,
                    "error": message,
                    "duration_ms": round((now - started_at) * 1000, 3),
                },
            )

    async def _cancel_job(self, job_id: str) -> None:
        current = self._store.get_job(job_id)
        if current is None:
            self.discard_job_directory(job_id)
            return
        if current.status in TERMINAL_STATUSES:
            self.discard_job_directory(job_id)
            return
        finished = await self._finish_job(
            job_id,
            JobStatus.CANCELLED,
            now=self._now(),
        )
        if finished:
            logger.info(
                "job.cancelled",
                extra={
                    "event": "job.cancelled",
                    "job_id": job_id,
                    "model_id": current.model,
                    "request_id": current.request_id,
                },
            )

    async def _finish_job(
        self,
        job_id: str,
        target: JobStatus,
        *,
        now: float,
        result: dict[str, Any] | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> bool:
        expires_at = now + self._settings.gateway.jobs.retention_seconds
        try:
            self._store.transition(
                job_id,
                target,
                now=now,
                result=result,
                error_code=error_code,
                error_message=error_message,
                expires_at=expires_at,
            )
        except JobNotFoundError:
            self.discard_job_directory(job_id)
            return False
        except InvalidJobTransition:
            self._cleanup_if_terminal(job_id)
            return False
        self.discard_job_directory(job_id)
        return True

    def _cleanup_if_terminal(self, job_id: str) -> None:
        job = self._store.get_job(job_id)
        if job is None or job.status in TERMINAL_STATUSES:
            self.discard_job_directory(job_id)


def _classify_failure(
    exc: WorkerStartupFailed | SupervisorUnavailable | WorkerError,
) -> ChunkFailure:
    if isinstance(exc, WorkerStartupFailed):
        retryable = exc.code not in {"model_not_found", "model_disabled"}
        return ChunkFailure(exc.code, exc.message, retryable)
    if isinstance(exc, SupervisorUnavailable):
        return ChunkFailure(
            "worker_unavailable",
            "The worker control plane is unavailable.",
            True,
        )
    message = exc.message or "The transcription worker is unavailable."
    code = exc.code or (
        "worker_unavailable" if exc.status_code is None else "worker_failure"
    )
    if exc.retryable is not None:
        retryable = exc.retryable
    else:
        retryable = exc.status_code is None or exc.status_code >= 500
    return ChunkFailure(code, message, retryable)


__all__ = ["JobManager", "MAX_CHUNK_RETRIES", "job_work_directory"]
