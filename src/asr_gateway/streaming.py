"""Gateway-buffered WebSocket streaming with VAD-ended utterance commits.

The versioned endpoint at ``/v1/audio/stream`` accepts raw 16 kHz mono signed
16-bit little-endian PCM or containerized media (decoded with ffmpeg at end of
input). Gateway VAD endpointing commits utterances; each committed utterance is
transcribed through the normal per-model scheduler and worker contract and runs
the deterministic post-processing seam before a final event is emitted.

Batch-only models are served in ``pseudo_streaming`` mode: partial events are
previews of the committed utterance transcription emitted immediately before
the final event, never token-level streaming.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import shutil
import threading
import uuid
import wave
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
from fastapi import WebSocket
from starlette.websockets import WebSocketDisconnect

from asr_contracts import (
    WorkerChunk,
    WorkerModel,
    WorkerTranscribeOptions,
    WorkerTranscribeRequest,
)
from asr_contracts.http import parse_bearer_token
from asr_gateway.audio import AudioNormalizeError, normalize_to_wav_16k_mono, probe_duration
from asr_gateway.chunking import AudioChunk, build_chunks, plan_chunks
from asr_gateway.config import ApiPrincipal, Settings
from asr_gateway.errors import ApiError
from asr_gateway.manifest import ModelEntry
from asr_gateway.metrics import Metrics
from asr_gateway.postprocess import PostProcessor, process_final_text
from asr_gateway.scheduler import (
    ModelScheduler,
    SchedulerCancelled,
    SchedulerRegistry,
    SyncRequestCancelled,
    SyncWaitTimeout,
)
from asr_gateway.supervisor_client import SupervisorUnavailable, WorkerStartupFailed
from asr_gateway.vad import (
    FRAME_SAMPLES,
    SAMPLE_RATE,
    SpeechRegion,
    VadError,
    VadParameters,
    VoiceActivityDetector,
)
from asr_gateway.validation import (
    ensure_model_allowed,
    resolve_model_reference,
    validate_language_hint,
)
from asr_gateway.wav_io import WavError, inspect_wav, validate_normalized_wav, write_wav_slice
from asr_gateway.worker_call import WorkerCall
from asr_gateway.worker_client import WorkerClient, WorkerError
from asr_gateway.worker_router import WorkerRouter

logger = logging.getLogger("asr_gateway.streaming")

PROTOCOL_VERSION = "1"
STREAM_ENDPOINT = "/v1/audio/stream"
PCM_INPUT_FORMAT = "pcm_s16le"
STREAM_INPUT_FORMATS: tuple[str, ...] = (
    PCM_INPUT_FORMAT,
    "wav",
    "mp3",
    "m4a",
    "ogg",
    "opus",
    "webm",
    "flac",
)
STREAM_EVENTS: tuple[str, ...] = (
    "session.status",
    "partial",
    "final",
    "utterance.summary",
    "error",
)
STREAM_CONTROL_MESSAGES: tuple[str, ...] = ("end", "pause", "resume", "cancel")

_PCM_ALIASES = frozenset({"pcm", "pcm16", "pcm_s16le", "s16le", "raw"})
_CONTAINER_FORMATS = frozenset({"wav", "mp3", "m4a", "ogg", "opus", "webm", "flac"})
_CONTAINER_SUFFIXES = {
    "wav": ".wav",
    "mp3": ".mp3",
    "m4a": ".m4a",
    "ogg": ".ogg",
    "opus": ".opus",
    "webm": ".webm",
    "flac": ".flac",
}
_FRAME_BYTES = FRAME_SAMPLES * 2
_STOP = object()


class SlowConsumerError(Exception):
    """A client stopped reading events and overflowed its bounded queue."""


class StreamingSessionRegistry:
    """Process-wide concurrency gate for active streaming sessions."""

    def __init__(self, max_concurrent_sessions: int) -> None:
        if max_concurrent_sessions < 1:
            raise ValueError("max_concurrent_sessions must be at least 1")
        self._max_concurrent_sessions = max_concurrent_sessions
        self._active = 0
        self._lock = threading.Lock()

    @property
    def active(self) -> int:
        with self._lock:
            return self._active

    @property
    def max_concurrent_sessions(self) -> int:
        return self._max_concurrent_sessions

    def try_acquire(self) -> bool:
        with self._lock:
            if self._active >= self._max_concurrent_sessions:
                return False
            self._active += 1
            return True

    def release(self) -> None:
        with self._lock:
            if self._active > 0:
                self._active -= 1


def streaming_limits_payload(settings: Settings) -> dict[str, int | float]:
    streaming = settings.gateway.streaming
    return {
        "max_frame_bytes": streaming.max_frame_bytes,
        "max_message_bytes": streaming.max_message_bytes,
        "max_session_duration_seconds": streaming.max_session_duration_seconds,
        "max_concurrent_sessions": streaming.max_concurrent_sessions,
        "max_utterance_seconds": streaming.max_utterance_seconds,
        "max_pending_utterances": streaming.max_pending_utterances,
        "outgoing_queue_size": streaming.outgoing_queue_size,
        "max_buffered_bytes": streaming.max_buffered_bytes,
    }


def model_streaming_payload(
    capabilities: dict[str, object],
    *,
    limits: dict[str, int | float] | None = None,
) -> dict[str, Any]:
    native = bool(capabilities.get("streaming", False))
    payload: dict[str, Any] = {
        "supported": True,
        "mode": "pseudo_streaming",
        "native_worker_streaming": native,
        "endpoint": STREAM_ENDPOINT,
        "protocol_version": PROTOCOL_VERSION,
        "input_formats": list(STREAM_INPUT_FORMATS),
        "events": list(STREAM_EVENTS),
        "control_messages": list(STREAM_CONTROL_MESSAGES),
    }
    if limits is not None:
        payload["limits"] = dict(limits)
    return payload


def resolve_stream_input_format(raw: str | None) -> str:
    if raw is None or not raw.strip():
        return PCM_INPUT_FORMAT
    normalized = raw.strip().lower()
    if normalized == "auto":
        return "auto"
    if normalized in _PCM_ALIASES:
        return PCM_INPUT_FORMAT
    if normalized in _CONTAINER_FORMATS:
        return normalized
    supported = ", ".join(STREAM_INPUT_FORMATS)
    raise ApiError(
        422,
        f"Unsupported streaming input_format {raw!r}. Supported formats: {supported}.",
        code="unsupported_input_format",
        param="input_format",
    )


def detect_input_format(sample: bytes, *, requested: str) -> str:
    if requested != "auto":
        return requested
    if sample.startswith(b"RIFF"):
        return "wav"
    if sample.startswith(b"OggS"):
        return "ogg"
    if sample.startswith(b"\x1a\x45\xdf\xa3"):
        return "webm"
    if sample.startswith(b"fLaC"):
        return "flac"
    if sample.startswith(b"ID3") or sample[:2] in {
        b"\xff\xfb",
        b"\xff\xf3",
        b"\xff\xf2",
    }:
        return "mp3"
    if len(sample) >= 8 and sample[4:8] == b"ftyp":
        return "m4a"
    return PCM_INPUT_FORMAT


def authenticate_websocket(websocket: WebSocket) -> ApiPrincipal:
    """Authenticate a streaming session from headers or an explicit query token."""

    state = websocket.app.state
    token = parse_bearer_token(websocket.headers.get("authorization"))
    if token is None:
        for name in ("api_key", "access_token", "token"):
            value = websocket.query_params.get(name)
            if value:
                token = value.strip()
                break
    if token is None:
        raise ApiError(
            401,
            "Missing API key. Provide Authorization: Bearer <key> or api_key query parameter.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    auth = state.key_service.authenticate(token)
    if auth is None:
        raise ApiError(
            401,
            "Incorrect API key provided.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    if auth.expired:
        raise ApiError(
            401,
            "API key has expired.",
            code="invalid_api_key",
            headers={"WWW-Authenticate": "Bearer"},
        )
    principal = cast(ApiPrincipal, auth.principal)
    retry_after = state.rate_limiter.check(
        principal.key_id or principal.label, principal.rate_limit_per_minute
    )
    if retry_after is not None:
        raise ApiError(
            429,
            "Rate limit exceeded for this API key. Retry after the limit window.",
            error_type="rate_limit_error",
            code="rate_limit_exceeded",
            headers={"Retry-After": str(retry_after)},
        )
    return principal


def _error_payload(exc: ApiError) -> dict[str, Any]:
    return {
        "message": exc.message,
        "type": exc.error_type,
        "param": exc.param,
        "code": exc.code,
        "status_code": exc.status_code,
    }


def _close_code_for(exc: ApiError) -> int:
    if exc.status_code == 401:
        return 4401
    if exc.status_code == 403:
        return 4403
    if exc.status_code == 404:
        return 4404
    if exc.status_code == 413:
        return 1009
    if exc.status_code == 429:
        return 4429
    if exc.status_code == 503:
        return 1013
    return 4400


class SessionEmitter:
    """Owns stable event IDs and a bounded outgoing event queue."""

    def __init__(
        self,
        *,
        websocket: WebSocket,
        session_id: str,
        clock: Callable[[], float],
        queue_size: int,
    ) -> None:
        self._websocket = websocket
        self._session_id = session_id
        self._clock = clock
        self._queue_size = queue_size
        self._queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=queue_size)
        self._sender_task: asyncio.Task[None] | None = None
        self._failed = False
        self._sequence = 0

    @property
    def session_id(self) -> str:
        return self._session_id

    def start(self) -> None:
        if self._sender_task is None:
            self._sender_task = asyncio.create_task(
                self._sender_loop(), name=f"asr-stream-sender-{self._session_id}"
            )

    def build_event(self, event_type: str, **fields: Any) -> dict[str, Any]:
        sequence = self._sequence
        self._sequence += 1
        event: dict[str, Any] = {
            "type": event_type,
            "session_id": self._session_id,
            "event_id": f"{self._session_id}:{sequence:06d}",
            "sequence": sequence,
            "timestamp": float(self._clock()),
        }
        event.update(fields)
        return event

    def emit(self, event_type: str, **fields: Any) -> dict[str, Any]:
        if self._failed:
            raise SlowConsumerError()
        event = self.build_event(event_type, **fields)
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            self._failed = True
            raise SlowConsumerError() from None
        return event

    def emit_error(
        self, exc: ApiError, *, fatal: bool = True
    ) -> dict[str, Any]:
        return self.emit(
            "error",
            error=_error_payload(exc),
            fatal=fatal,
        )

    async def send_event_direct(self, event: dict[str, Any], *, timeout: float = 1.0) -> bool:
        try:
            await asyncio.wait_for(self._websocket.send_json(event), timeout=timeout)
        except Exception:
            return False
        return True

    async def _sender_loop(self) -> None:
        try:
            while True:
                event = await self._queue.get()
                if event is _STOP:
                    return
                await self._websocket.send_json(event)
        except asyncio.CancelledError:
            raise
        except (WebSocketDisconnect, RuntimeError, Exception):
            self._failed = True

    async def finish(self) -> None:
        if self._sender_task is None:
            return
        if self._failed:
            await self.abort()
            return
        try:
            await asyncio.wait_for(self._queue.put(_STOP), timeout=1.0)
            await asyncio.wait_for(self._sender_task, timeout=5.0)
        except TimeoutError:
            await self.abort()
            raise SlowConsumerError() from None
        except asyncio.CancelledError:
            await self.abort()
            raise

    async def abort(self) -> None:
        task = self._sender_task
        self._sender_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


@dataclass(frozen=True)
class UtteranceWork:
    utterance_id: str
    index: int
    start_sample: int
    end_sample: int
    pcm_bytes: bytes | None = None
    chunks: list[AudioChunk] | None = None


class _AlwaysSpeechVadSession:
    """Fallback for path-only test VAD detectors: treat all audio as speech."""

    def probability(self, frame: Any) -> float:
        del frame
        return 1.0


class StreamingSession:
    """One authenticated WebSocket streaming session."""

    def __init__(
        self,
        *,
        websocket: WebSocket,
        emitter: SessionEmitter,
        session_id: str,
        principal: ApiPrincipal,
        model: ModelEntry,
        settings: Settings,
        clock: Callable[[], float],
        input_format: str,
        language_hint: str | None,
        adapter_options: dict[str, Any],
        vad_detector: VoiceActivityDetector,
        router: WorkerRouter,
        worker_client: WorkerClient,
        schedulers: SchedulerRegistry,
        post_processor: PostProcessor,
        metrics: Metrics | None,
    ) -> None:
        self._websocket = websocket
        self._emitter = emitter
        self._session_id = session_id
        self._principal = principal
        self._model = model
        self._settings = settings
        self._streaming = settings.gateway.streaming
        self._vad_params: VadParameters = settings.gateway.vad.parameters()
        self._clock = clock
        self._requested_input_format = input_format
        self._effective_input_format = (
            PCM_INPUT_FORMAT if input_format == "auto" else input_format
        )
        self._auto_format_pending = input_format == "auto"
        self._language_hint = language_hint
        self._adapter_options = adapter_options
        self._vad_detector = vad_detector
        self._router = router
        self._worker_client = worker_client
        self._schedulers = schedulers
        self._post_processor = post_processor
        self._metrics = metrics
        self._work_dir = settings.state_directory / "streaming" / session_id
        self._started_at = float(clock())
        self._audio_duration_seconds = 0.0
        self._disconnected = False
        self._paused = False
        self._cancelled = False
        self._fatal_error: BaseException | None = None
        self._fatal_event = asyncio.Event()
        self._queue: asyncio.Queue[UtteranceWork | object] = asyncio.Queue(
            maxsize=self._streaming.max_pending_utterances
        )
        self._processor_task: asyncio.Task[None] | None = None
        self._vad_session: Any = self._create_vad_session()

        # Raw PCM streaming state.
        self._pending_pcm = bytearray()
        self._received_pcm_bytes = 0
        self._received_pcm_samples = 0
        self._frame_index = 0
        self._active = False
        self._utterance_start_sample: int | None = None
        self._utterance_pcm = bytearray()
        self._last_speech_end_sample = 0
        self._silence_samples = 0
        self._utterance_counter = 0
        self._completed_utterances = 0

        # Container streaming state (decoded with ffmpeg when input ends).
        self._container_data = bytearray()
        self._container_bytes_received = 0

    @property
    def disconnected(self) -> bool:
        return self._disconnected

    @property
    def input_format(self) -> str:
        return self._effective_input_format

    @property
    def model_id(self) -> str:
        return self._model.id

    def _create_vad_session(self) -> Any:
        opener = getattr(self._vad_detector, "open_stream", None)
        if callable(opener):
            session = opener()
            if hasattr(session, "probability"):
                return session
        return _AlwaysSpeechVadSession()

    async def run(self) -> None:
        self._processor_task = asyncio.create_task(
            self._processor_loop(), name=f"asr-stream-processor-{self._session_id}"
        )
        self._emit_started()
        try:
            await self._receive_loop()
        finally:
            await self._shutdown_processor()

    def _emit_started(self) -> None:
        limits = streaming_limits_payload(self._settings)
        native_streaming = bool(
            self._model.capabilities.get("streaming", False)
        )
        self._emitter.emit(
            "session.status",
            status="started",
            model=self._model.id,
            mode="pseudo_streaming",
            native_worker_streaming=native_streaming,
            input_format=self._effective_input_format,
            requested_input_format=self._requested_input_format,
            sample_rate=SAMPLE_RATE,
            channels=1,
            protocol_version=PROTOCOL_VERSION,
            events=list(STREAM_EVENTS),
            control_messages=list(STREAM_CONTROL_MESSAGES),
            limits=limits,
        )

    async def _shutdown_processor(self) -> None:
        task = self._processor_task
        self._processor_task = None
        if task is None:
            return
        if not task.done():
            task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            try:
                await task
            except SlowConsumerError:
                # Slow-consumer errors are surfaced to the outer handler.
                pass
            except Exception:
                pass

    async def _receive_loop(self) -> None:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + self._streaming.max_session_duration_seconds
        while True:
            if self._fatal_error is not None:
                raise self._fatal_error
            self._check_elapsed()
            remaining = deadline - loop.time()
            if remaining <= 0:
                raise self._duration_error()
            receive_task = asyncio.create_task(self._websocket.receive())
            fatal_task = asyncio.create_task(self._fatal_event.wait())
            done, pending = await asyncio.wait(
                {receive_task, fatal_task},
                timeout=remaining,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                for task in (receive_task, fatal_task):
                    if not task.done():
                        task.cancel()
                for task in (receive_task, fatal_task):
                    with contextlib.suppress(asyncio.CancelledError, Exception):
                        await task
                raise self._duration_error()
            for task in cast(set[asyncio.Task[Any]], pending):
                task.cancel()
            for task in cast(set[asyncio.Task[Any]], pending):
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await task
            if fatal_task in done and self._fatal_error is not None:
                if not receive_task.done():
                    receive_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await receive_task
                raise cast(BaseException, self._fatal_error)
            if not receive_task.done():
                raise RuntimeError("receive loop woke without a message")
            message = receive_task.result()
            message_type = message.get("type")
            if message_type == "websocket.disconnect":
                self._disconnected = True
                return
            if message_type != "websocket.receive":
                continue
            bytes_data = message.get("bytes")
            text_data = message.get("text")
            if bytes_data is not None:
                await self._handle_binary(bytes_data)
            elif text_data is not None:
                should_stop = await self._handle_text(text_data)
                if should_stop:
                    return

    async def _handle_binary(self, data: bytes) -> None:
        if len(data) > self._streaming.max_frame_bytes:
            raise ApiError(
                413,
                f"Audio frame exceeds the maximum frame size of "
                f"{self._streaming.max_frame_bytes} bytes.",
                code="frame_too_large",
                param="frame",
            )
        self._check_elapsed()
        if self._paused:
            return
        if self._auto_format_pending and data:
            self._effective_input_format = detect_input_format(
                data, requested="auto"
            )
            self._auto_format_pending = False
        if self._effective_input_format == PCM_INPUT_FORMAT:
            await self._feed_pcm(data)
        else:
            self._append_container(data)

    def _append_container(self, data: bytes) -> None:
        self._check_elapsed()
        self._container_bytes_received += len(data)
        if self._container_bytes_received > self._streaming.max_buffered_bytes:
            raise ApiError(
                413,
                f"Buffered streaming audio exceeds the maximum of "
                f"{self._streaming.max_buffered_bytes} bytes.",
                code="buffered_audio_too_large",
                param="audio",
            )
        self._container_data.extend(data)

    async def _feed_pcm(self, data: bytes) -> None:
        if not data:
            return
        self._received_pcm_bytes += len(data)
        if self._received_pcm_bytes > self._streaming.max_buffered_bytes:
            raise ApiError(
                413,
                f"Streamed audio exceeds the maximum buffered size of "
                f"{self._streaming.max_buffered_bytes} bytes.",
                code="buffered_audio_too_large",
                param="audio",
            )
        self._received_pcm_samples = self._received_pcm_bytes // 2
        duration = self._received_pcm_samples / SAMPLE_RATE
        self._audio_duration_seconds = duration
        self._check_audio_duration(duration)
        self._pending_pcm.extend(data)
        while len(self._pending_pcm) >= _FRAME_BYTES:
            frame = bytes(self._pending_pcm[:_FRAME_BYTES])
            del self._pending_pcm[:_FRAME_BYTES]
            await self._process_pcm_frame(frame, frame_samples=FRAME_SAMPLES)

    def _check_elapsed(self) -> None:
        elapsed = float(self._clock()) - self._started_at
        if elapsed > self._streaming.max_session_duration_seconds:
            raise self._duration_error()

    def _check_audio_duration(self, audio_seconds: float) -> None:
        if audio_seconds > self._streaming.max_session_duration_seconds:
            raise self._duration_error()

    def _check_duration(self, audio_seconds: float) -> None:
        self._check_audio_duration(audio_seconds)
        self._check_elapsed()

    def _duration_error(self) -> ApiError:
        return ApiError(
            422,
            f"Streaming session exceeded the maximum duration of "
            f"{self._streaming.max_session_duration_seconds:.1f}s.",
            code="session_duration_exceeded",
            param="duration",
        )

    async def _process_pcm_frame(self, frame: bytes, *, frame_samples: int) -> None:
        frame_start = self._frame_index * FRAME_SAMPLES
        self._frame_index += 1
        actual_samples = min(frame_samples, max(0, self._received_pcm_samples - frame_start))
        frame_end = frame_start + actual_samples
        pcm = np.frombuffer(frame[:frame_samples * 2], dtype="<i2").astype(np.float32) / 32768.0
        if pcm.size < FRAME_SAMPLES:
            padded = np.zeros(FRAME_SAMPLES, dtype=np.float32)
            padded[: pcm.size] = pcm
            vad_frame = padded
        else:
            vad_frame = pcm[:FRAME_SAMPLES]
        probability = float(self._vad_session.probability(vad_frame))
        threshold = self._vad_params.threshold
        if not self._active:
            if probability < threshold:
                return
            self._active = True
            self._utterance_start_sample = frame_start
            self._utterance_pcm = bytearray()
            self._last_speech_end_sample = frame_end
            self._silence_samples = 0
        self._utterance_pcm.extend(frame[:actual_samples * 2])
        if probability >= threshold:
            self._last_speech_end_sample = frame_end
            self._silence_samples = 0
        else:
            self._silence_samples += actual_samples
        min_silence_samples = int(
            SAMPLE_RATE * self._vad_params.min_silence_duration_ms / 1000
        )
        pad_samples = int(SAMPLE_RATE * self._vad_params.speech_pad_ms / 1000)
        max_chunk_seconds = min(
            self._model.chunk_max_seconds,
            self._streaming.max_utterance_seconds,
        )
        max_utterance_samples = max(1, int(max_chunk_seconds * SAMPLE_RATE))
        if (
            self._silence_samples >= min_silence_samples
            and self._utterance_start_sample is not None
        ):
            end_sample = min(frame_end, self._last_speech_end_sample + pad_samples)
            await self._commit_active_utterance(end_sample)
        elif (
            self._utterance_start_sample is not None
            and frame_end - self._utterance_start_sample >= max_utterance_samples
        ):
            await self._commit_active_utterance(frame_end)

    async def _commit_active_utterance(self, end_sample: int) -> None:
        start_sample = self._utterance_start_sample
        last_speech_end = self._last_speech_end_sample
        min_speech_samples = int(
            SAMPLE_RATE * self._vad_params.min_speech_duration_ms / 1000
        )
        if start_sample is None:
            self._reset_active_utterance()
            return
        if last_speech_end - start_sample < min_speech_samples:
            self._reset_active_utterance()
            return
        self._utterance_counter += 1
        utterance_index = self._utterance_counter
        utterance_id = f"{self._session_id}:utt:{utterance_index:06d}"
        available_samples = len(self._utterance_pcm) // 2
        clipped_end = max(
            start_sample + 1,
            min(end_sample, start_sample + available_samples),
        )
        pcm_bytes = bytes(self._utterance_pcm[: (clipped_end - start_sample) * 2])
        self._reset_active_utterance()
        if not pcm_bytes:
            return
        work = UtteranceWork(
            utterance_id=utterance_id,
            index=utterance_index,
            start_sample=start_sample,
            end_sample=clipped_end,
            pcm_bytes=pcm_bytes,
        )
        await self._enqueue_utterance(work)

    def _reset_active_utterance(self) -> None:
        self._active = False
        self._utterance_start_sample = None
        self._utterance_pcm = bytearray()
        self._last_speech_end_sample = 0
        self._silence_samples = 0

    async def _put_queue(self, item: Any, *, wait: bool) -> None:
        if self._fatal_error is not None:
            raise self._fatal_error
        if not wait:
            try:
                self._queue.put_nowait(item)
            except asyncio.QueueFull:
                if isinstance(item, UtteranceWork):
                    raise self._backpressure_error() from None
                raise
            return
        put_task = asyncio.create_task(self._queue.put(item))
        fatal_task = asyncio.create_task(self._fatal_event.wait())
        done, pending = await asyncio.wait(
            {put_task, fatal_task}, return_when=asyncio.FIRST_COMPLETED
        )
        for task in pending:
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task
        if put_task in done:
            put_task.result()
            return
        if self._fatal_error is not None:
            raise self._fatal_error
        raise asyncio.CancelledError()

    async def _enqueue_utterance(
        self, work: UtteranceWork, *, wait: bool = False
    ) -> None:
        await self._put_queue(work, wait=wait)

    async def _flush_pcm_end(self) -> None:
        if self._received_pcm_bytes == 0:
            raise ApiError(
                422,
                "The streaming session received no audio data.",
                code="empty_file",
                param="audio",
            )
        if len(self._pending_pcm) % 2 != 0:
            raise ApiError(
                422,
                "Raw PCM s16le audio must contain an even number of bytes.",
                code="invalid_audio",
                param="audio",
            )
        if self._pending_pcm:
            remaining = bytes(self._pending_pcm)
            self._pending_pcm.clear()
            padded = remaining + b"\x00" * (_FRAME_BYTES - len(remaining))
            await self._process_pcm_frame(
                padded, frame_samples=len(remaining) // 2
            )
        if self._active and self._utterance_start_sample is not None:
            pad_samples = int(SAMPLE_RATE * self._vad_params.speech_pad_ms / 1000)
            if self._silence_samples > 0:
                end_sample = min(
                    self._received_pcm_samples,
                    self._last_speech_end_sample + pad_samples,
                )
            else:
                end_sample = self._received_pcm_samples
            await self._commit_active_utterance(end_sample)

    async def _flush_active_for_pause(self) -> None:
        if (
            self._effective_input_format != PCM_INPUT_FORMAT
            or not self._active
            or self._utterance_start_sample is None
        ):
            return
        pad_samples = int(SAMPLE_RATE * self._vad_params.speech_pad_ms / 1000)
        end_sample = min(
            self._received_pcm_samples,
            self._last_speech_end_sample + pad_samples,
        )
        await self._commit_active_utterance(end_sample)

    async def _finish_input(self) -> None:
        self._check_elapsed()
        if self._effective_input_format == PCM_INPUT_FORMAT:
            await self._flush_pcm_end()
        else:
            await self._process_container()
        if self._fatal_error is not None:
            raise self._fatal_error
        await self._put_queue(_STOP, wait=True)
        task = self._processor_task
        if task is not None:
            await task
        if self._fatal_error is not None:
            raise self._fatal_error

    async def _process_container(self) -> None:
        if not self._container_data:
            raise ApiError(
                422,
                "The streaming session received no audio data.",
                code="empty_file",
                param="audio",
            )
        self._work_dir.mkdir(parents=True, exist_ok=True)
        suffix = _CONTAINER_SUFFIXES.get(self._effective_input_format, ".bin")
        input_path = self._work_dir / f"input{suffix}"
        await asyncio.to_thread(input_path.write_bytes, bytes(self._container_data))
        try:
            upload_duration = float(
                await asyncio.to_thread(probe_duration, input_path)
            )
        except Exception:
            raise ApiError(
                415,
                "Unsupported or undecodable streaming audio.",
                code="unsupported_audio_format",
                param="input_format",
            ) from None
        self._check_audio_duration(upload_duration)
        normalized_path = self._work_dir / "normalized.wav"
        try:
            await asyncio.to_thread(
                normalize_to_wav_16k_mono, input_path, normalized_path
            )
        except AudioNormalizeError:
            raise ApiError(
                415,
                "Unsupported or undecodable streaming audio.",
                code="unsupported_audio_format",
                param="input_format",
            ) from None
        try:
            duration = float(await asyncio.to_thread(probe_duration, normalized_path))
        except Exception:
            raise ApiError(
                422,
                "The streaming audio could not be decoded.",
                code="invalid_audio",
                param="audio",
            ) from None
        self._audio_duration_seconds = duration
        self._check_duration(duration)
        chunk_max_seconds = min(
            self._model.chunk_max_seconds,
            self._streaming.max_utterance_seconds,
        )
        try:
            chunks = await asyncio.to_thread(
                build_chunks,
                normalized_path,
                self._work_dir / "chunks",
                self._vad_detector,
                chunk_max_seconds=chunk_max_seconds,
            )
        except (VadError, WavError) as exc:
            raise ApiError(
                422,
                f"The streaming audio could not be processed: {exc}",
                code="invalid_audio",
                param="audio",
            ) from exc
        for chunk in chunks:
            self._utterance_counter += 1
            utterance_id = f"{self._session_id}:utt:{self._utterance_counter:06d}"
            await self._enqueue_utterance(
                UtteranceWork(
                    utterance_id=utterance_id,
                    index=self._utterance_counter,
                    start_sample=chunk.start_sample,
                    end_sample=chunk.end_sample,
                    chunks=[chunk],
                ),
                wait=True,
            )

    async def _processor_loop(self) -> None:
        while True:
            item = await self._queue.get()
            if item is _STOP:
                return
            work = cast(UtteranceWork, item)
            try:
                await self._process_utterance(work)
            except asyncio.CancelledError:
                raise
            except SlowConsumerError as exc:
                self._fatal_error = exc
                self._fatal_event.set()
                return
            except BaseException as exc:
                self._fatal_error = exc
                self._fatal_event.set()
                return

    def _prepare_chunks(self, work: UtteranceWork) -> list[AudioChunk]:
        if work.chunks is not None:
            return work.chunks
        if self._model.path is None:
            raise ApiError(
                500,
                "The selected model has no configured path.",
                error_type="server_error",
                code="model_misconfigured",
            )
        utterance_dir = self._work_dir / "utterances" / f"{work.index:06d}"
        utterance_dir.mkdir(parents=True, exist_ok=True)
        source_path = utterance_dir / "utterance.wav"
        pcm_bytes = work.pcm_bytes or b""
        with wave.open(str(source_path), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(pcm_bytes)
        info = inspect_wav(source_path)
        validate_normalized_wav(info)
        chunk_max_seconds = min(
            self._model.chunk_max_seconds,
            self._streaming.max_utterance_seconds,
        )
        spans = plan_chunks(
            [SpeechRegion(start_sample=0, end_sample=info.frames)],
            total_samples=info.frames,
            sample_rate=info.sample_rate,
            chunk_max_seconds=chunk_max_seconds,
        )
        chunks: list[AudioChunk] = []
        short_id = work.utterance_id.rsplit(":", 1)[-1]
        for index, (span_start, span_end) in enumerate(spans):
            chunk_id = f"{short_id}-chunk-{index:03d}"
            destination = utterance_dir / f"{chunk_id}.wav"
            write_wav_slice(source_path, destination, info, span_start, span_end)
            chunks.append(
                AudioChunk(
                    id=chunk_id,
                    path=destination,
                    start=(work.start_sample + span_start) / SAMPLE_RATE,
                    end=(work.start_sample + span_end) / SAMPLE_RATE,
                    start_sample=work.start_sample + span_start,
                    end_sample=work.start_sample + span_end,
                )
            )
        return chunks

    async def _process_utterance(self, work: UtteranceWork) -> None:
        chunks = await asyncio.to_thread(self._prepare_chunks, work)
        if not chunks:
            return
        if self._model.path is None:
            raise ApiError(
                500,
                "The selected model has no configured path.",
                error_type="server_error",
                code="model_misconfigured",
            )
        request_id = f"{self._session_id}-utt-{work.index:06d}"
        worker_request = WorkerTranscribeRequest(
            request_id=request_id[:128],
            model=WorkerModel(id=self._model.id, path=str(self._model.path)),
            chunks=[
                WorkerChunk(
                    id=chunk.id,
                    path=str(chunk.path),
                    start=chunk.start,
                    end=chunk.end,
                )
                for chunk in chunks
            ],
            options=WorkerTranscribeOptions(
                language=self._language_hint,
                adapter_options=self._adapter_options,
            ),
        )
        scheduler: ModelScheduler | None = self._schedulers.get(self._model.id)
        if scheduler is None:
            raise ApiError(
                500,
                f"No scheduler is configured for model {self._model.id!r}.",
                error_type="server_error",
                code="model_misconfigured",
            )
        operation = WorkerCall(
            router=self._router,
            client=self._worker_client,
            model=self._model,
            request=worker_request,
            request_id=request_id,
            metrics=self._metrics,
        )
        try:
            result = await scheduler.run_sync(
                operation,
                timeout=self._settings.gateway.limits.sync_max_wait_seconds,
                request_id=request_id,
            )
        except SyncWaitTimeout:
            raise ApiError(
                503,
                f"The streaming worker for model {self._model.id!r} waited too long.",
                error_type="server_error",
                code="stream_worker_timeout",
                headers={"Retry-After": "5"},
            ) from None
        except SyncRequestCancelled:
            raise ApiError(
                409, "The streaming utterance was cancelled.", code="stream_cancelled"
            ) from None
        except SchedulerCancelled:
            raise ApiError(
                409, "The streaming utterance was cancelled.", code="stream_cancelled"
            ) from None
        except WorkerStartupFailed as exc:
            raise ApiError(
                503,
                f"The transcription worker for model {self._model.id!r} "
                f"could not be started: {exc.message}",
                error_type="server_error",
                code=exc.code,
                headers={"Retry-After": str(exc.retry_after)},
            ) from None
        except SupervisorUnavailable:
            raise ApiError(
                503,
                "The worker control plane is unavailable. Retry the request.",
                error_type="server_error",
                code="worker_unavailable",
                headers={"Retry-After": "5"},
            ) from None
        except WorkerError:
            raise ApiError(
                503,
                "The transcription worker is unavailable. Retry the request.",
                error_type="server_error",
                code="worker_unavailable",
                headers={"Retry-After": "5"},
            ) from None
        if self._metrics is not None:
            self._metrics.record_chunks_processed(self._model.id, len(result.chunks))
        raw_parts = [
            chunk_result.text.strip()
            for chunk_result in result.chunks
            if chunk_result.text.strip()
        ]
        raw_text = " ".join(raw_parts)
        language = (
            result.language
            or next(
                (
                    chunk_result.language
                    for chunk_result in result.chunks
                    if chunk_result.language
                ),
                None,
            )
            or self._language_hint
        )
        processing = process_final_text(
            self._post_processor,
            raw_text,
            model_id=self._model.id,
            language=language,
        )
        start_seconds = work.start_sample / SAMPLE_RATE
        end_seconds = work.end_sample / SAMPLE_RATE
        self._emitter.emit(
            "partial",
            utterance_id=work.utterance_id,
            utterance_index=work.index,
            text=raw_text,
            raw_text=raw_text,
            start=start_seconds,
            end=end_seconds,
            language=language,
            final=False,
            stable=False,
            pseudo=True,
        )
        self._emitter.emit(
            "final",
            utterance_id=work.utterance_id,
            utterance_index=work.index,
            text=processing.text,
            raw_text=processing.raw_text,
            start=start_seconds,
            end=end_seconds,
            language=language,
            processing=processing.metadata(),
            final=True,
            pseudo=True,
        )
        self._completed_utterances += 1
        self._emitter.emit(
            "utterance.summary",
            utterance_id=work.utterance_id,
            utterance_index=work.index,
            text=processing.text,
            raw_text=processing.raw_text,
            start=start_seconds,
            end=end_seconds,
            language=language,
            processing=processing.metadata(),
            utterances=self._completed_utterances,
        )

    async def _cancel_processor(self) -> None:
        task = self._processor_task
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task

    async def _handle_text(self, text: str) -> bool:
        self._check_elapsed()
        if len(text.encode("utf-8")) > self._streaming.max_message_bytes:
            raise ApiError(
                413,
                f"Control message exceeds the maximum size of "
                f"{self._streaming.max_message_bytes} bytes.",
                code="message_too_large",
                param="message",
            )
        try:
            payload = json.loads(text)
        except ValueError:
            self._emit_nonfatal_control_error(
                ApiError(
                    422,
                    "Control messages must be valid JSON objects.",
                    code="invalid_control",
                    param="message",
                )
            )
            return False
        if not isinstance(payload, dict):
            self._emit_nonfatal_control_error(
                ApiError(
                    422,
                    "Control messages must be JSON objects with a type field.",
                    code="invalid_control",
                    param="message",
                )
            )
            return False
        raw_type = payload.get("type")
        if not isinstance(raw_type, str) or not raw_type.strip():
            self._emit_nonfatal_control_error(
                ApiError(
                    422,
                    "Control messages require a non-empty type field.",
                    code="invalid_control",
                    param="type",
                )
            )
            return False
        control_type = raw_type.strip().lower()
        if control_type == "end":
            await self._finish_input()
            self._emitter.emit(
                "session.status",
                status="completed",
                reason="end",
                model=self._model.id,
                utterances=self._completed_utterances,
                utterances_committed=self._utterance_counter,
                duration_seconds=self._audio_duration_seconds,
                bytes_received=(
                    self._received_pcm_bytes
                    if self._effective_input_format == PCM_INPUT_FORMAT
                    else self._container_bytes_received
                ),
            )
            return True
        if control_type == "pause":
            if not self._paused:
                await self._flush_active_for_pause()
                self._paused = True
            self._emitter.emit(
                "session.status",
                status="paused",
                reason="control",
                model=self._model.id,
            )
            return False
        if control_type == "resume":
            if not self._paused:
                self._emit_nonfatal_control_error(
                    ApiError(
                        422,
                        "The streaming session is not paused.",
                        code="invalid_control",
                        param="type",
                    )
                )
                return False
            self._paused = False
            self._emitter.emit(
                "session.status",
                status="resumed",
                reason="control",
                model=self._model.id,
            )
            return False
        if control_type == "cancel":
            self._cancelled = True
            await self._cancel_processor()
            self._emitter.emit(
                "session.status",
                status="cancelled",
                reason="control",
                model=self._model.id,
                utterances=self._completed_utterances,
            )
            return True
        self._emit_nonfatal_control_error(
            ApiError(
                422,
                f"Unknown control message type {raw_type!r}. Supported controls: "
                f"{', '.join(STREAM_CONTROL_MESSAGES)}.",
                code="invalid_control",
                param="type",
            )
        )
        return False

    def _emit_nonfatal_control_error(self, exc: ApiError) -> None:
        self._emitter.emit_error(exc, fatal=False)

    def _backpressure_error(self) -> ApiError:
        return ApiError(
            503,
            f"The streaming session has {self._streaming.max_pending_utterances} "
            "utterances pending transcription. Retry or slow the audio stream.",
            error_type="server_error",
            code="stream_backpressure",
            headers={"Retry-After": "1"},
        )

    @property
    def cancelled(self) -> bool:
        return self._cancelled

    async def cleanup(self) -> None:
        try:
            await self._shutdown_processor()
        finally:
            shutil.rmtree(self._work_dir, ignore_errors=True)
            with contextlib.suppress(OSError):
                self._work_dir.parent.rmdir()


def _error_event_for_session(
    emitter: SessionEmitter, exc: ApiError
) -> dict[str, Any]:
    return emitter.build_event(
        "error",
        error=_error_payload(exc),
        fatal=True,
    )


async def stream_transcription(
    websocket: WebSocket,
) -> None:
    """FastAPI WebSocket route implementing ``/v1/audio/stream``."""

    app_state = websocket.app.state
    settings = cast(Settings, app_state.settings)
    streaming_settings = settings.gateway.streaming
    session_id = uuid.uuid4().hex
    await websocket.accept()
    emitter = SessionEmitter(
        websocket=websocket,
        session_id=session_id,
        clock=lambda: float(app_state.clock()),
        queue_size=streaming_settings.outgoing_queue_size,
    )
    emitter.start()
    registry = cast(StreamingSessionRegistry, app_state.streaming_sessions)
    acquired = False
    session: StreamingSession | None = None
    outcome = "failed"
    try:
        principal = authenticate_websocket(websocket)
        model = _resolve_stream_model(websocket, principal)
        effective = await app_state.capability_resolver.resolve(model)
        input_format = resolve_stream_input_format(
            websocket.query_params.get("input_format")
            or websocket.query_params.get("format")
        )
        sample_rate = websocket.query_params.get("sample_rate")
        if sample_rate is not None and sample_rate.strip() not in {"", "16000"}:
            raise ApiError(
                422,
                "Raw PCM streaming requires sample_rate=16000.",
                code="invalid_sample_rate",
                param="sample_rate",
            )
        channels = websocket.query_params.get("channels")
        if channels is not None and channels.strip() not in {"", "1"}:
            raise ApiError(
                422,
                "Streaming audio must be mono (channels=1).",
                code="invalid_channels",
                param="channels",
            )
        language_hint = _validate_stream_language(websocket, model, effective)
        prompt = websocket.query_params.get("prompt")
        task = (websocket.query_params.get("task") or "transcribe").strip().lower()
        target_language = websocket.query_params.get("target_language")
        if (websocket.query_params.get("aec") or "").strip().lower() in {
            "1",
            "true",
            "yes",
            "on",
        }:
            raise ApiError(
                422,
                "Acoustic echo cancellation is not supported by this gateway.",
                code="unsupported_capability",
                param="aec",
            )
        validate_stream_capability_query(
            model,
            effective,
            language_hint=language_hint,
            prompt=prompt,
            task=task,
            target_language=target_language,
        )
        adapter_options = _parse_stream_adapter_options(websocket)
        if not registry.try_acquire():
            raise ApiError(
                429,
                f"The maximum of {registry.max_concurrent_sessions} concurrent "
                "streaming sessions is active. Retry later.",
                error_type="rate_limit_error",
                code="stream_concurrency_exceeded",
                headers={"Retry-After": "1"},
            )
        acquired = True
        session = StreamingSession(
            websocket=websocket,
            emitter=emitter,
            session_id=session_id,
            principal=principal,
            model=model,
            settings=settings,
            clock=lambda: float(app_state.clock()),
            input_format=input_format,
            language_hint=language_hint,
            adapter_options=adapter_options,
            vad_detector=app_state.vad_detector,
            router=app_state.worker_router,
            worker_client=app_state.worker_client,
            schedulers=app_state.schedulers,
            post_processor=app_state.post_processor,
            metrics=getattr(app_state, "metrics", None),
        )
        if getattr(app_state, "metrics", None) is not None:
            app_state.metrics.record_streaming_session(model.id, "started")
        logger.info(
            "streaming.session_started",
            extra={
                "event": "streaming.session_started",
                "session_id": session_id,
                "model_id": model.id,
                "input_format": session.input_format,
            },
        )
        await session.run()
        if session.disconnected:
            outcome = "disconnected"
            await emitter.abort()
            return
        await emitter.finish()
        outcome = "cancelled" if session.cancelled else "completed"
        logger.info(
            "streaming.session_completed",
            extra={
                "event": "streaming.session_completed",
                "session_id": session_id,
                "model_id": session.model_id,
                "outcome": outcome,
            },
        )
        await websocket.close(code=1000)
    except SlowConsumerError:
        outcome = "slow_consumer"
        await emitter.abort()
        error_exc = ApiError(
            429,
            "The streaming client stopped reading events and exceeded the "
            f"backpressure queue of {streaming_settings.outgoing_queue_size} events.",
            error_type="rate_limit_error",
            code="slow_consumer",
        )
        event = _error_event_for_session(emitter, error_exc)
        await emitter.send_event_direct(event)
        with contextlib.suppress(Exception):
            await websocket.close(code=4408, reason="slow consumer")
    except WebSocketDisconnect:
        outcome = "disconnected"
        await emitter.abort()
    except ApiError as exc:
        outcome = "failed"
        logger.warning(
            "streaming.session_error",
            extra={
                "event": "streaming.session_error",
                "session_id": session_id,
                "model_id": session.model_id if session is not None else None,
                "error_code": exc.code,
            },
        )
        try:
            emitted = emitter.emit_error(exc)
            del emitted
            await emitter.finish()
        except SlowConsumerError:
            await emitter.abort()
            direct = _error_event_for_session(emitter, exc)
            await emitter.send_event_direct(direct)
        with contextlib.suppress(Exception):
            await websocket.close(code=_close_code_for(exc), reason=exc.code or "error")
    except Exception as exc:
        outcome = "failed"
        logger.exception(
            "streaming.session_failed",
            extra={
                "event": "streaming.session_failed",
                "session_id": session_id,
            },
        )
        internal = ApiError(
            500,
            "Internal server error.",
            error_type="server_error",
            code="internal_error",
        )
        try:
            emitter.emit_error(internal)
            await emitter.finish()
        except SlowConsumerError:
            await emitter.abort()
        with contextlib.suppress(Exception):
            await websocket.close(code=1011, reason="internal error")
        del exc
    finally:
        try:
            if session is not None:
                try:
                    await session.cleanup()
                finally:
                    if getattr(app_state, "metrics", None) is not None:
                        app_state.metrics.record_streaming_session(
                            session.model_id, outcome
                        )
        finally:
            await emitter.abort()
            if acquired:
                registry.release()


def _resolve_stream_model(
    websocket: WebSocket, principal: ApiPrincipal
) -> ModelEntry:
    model_reference = websocket.query_params.get("model")
    state = websocket.app.state
    resolved = resolve_model_reference(state.registry, model_reference or "")
    ensure_model_allowed(principal, resolved)
    return resolved


def _validate_stream_language(
    websocket: WebSocket, model: ModelEntry, effective: Any
) -> str | None:
    raw = websocket.query_params.get("language")
    return validate_language_hint(
        model,
        raw,
        languages=effective.languages,
        languages_restricted=effective.languages_restricted,
    )


def validate_stream_capability_query(
    model: ModelEntry,
    effective: Any,
    *,
    language_hint: str | None,
    prompt: str | None,
    task: str,
    target_language: str | None,
) -> None:
    from asr_gateway.validation import validate_requested_capabilities

    requested_task = task or "transcribe"
    if requested_task not in {"transcribe", "translate"}:
        raise ApiError(
            422,
            f"Task {requested_task!r} is not supported. Supported tasks: transcribe, translate.",
            code="unsupported_capability",
            param="task",
        )
    translation_requested = requested_task == "translate"
    validate_requested_capabilities(
        model,
        timestamp_granularities=[],
        diarization=False,
        diarize=False,
        task=requested_task,
        translation=translation_requested,
        prompt=prompt,
        stream=False,
        target_language=target_language if translation_requested else None,
        language=language_hint,
        capabilities=effective.capabilities,
        languages=effective.languages,
    )
    if translation_requested or target_language:
        raise ApiError(
            422,
            "Streaming translated utterance finals are not available yet.",
            code="unsupported_capability",
            param="task" if requested_task == "translate" else "target_language",
        )


def _parse_stream_adapter_options(websocket: WebSocket) -> dict[str, Any]:
    raw = websocket.query_params.get("adapter_options")
    if raw is None or not raw.strip():
        return {}
    from asr_gateway.validation import parse_adapter_options

    return parse_adapter_options(raw)


__all__ = [
    "PCM_INPUT_FORMAT",
    "PROTOCOL_VERSION",
    "STREAM_CONTROL_MESSAGES",
    "STREAM_ENDPOINT",
    "STREAM_EVENTS",
    "STREAM_INPUT_FORMATS",
    "SlowConsumerError",
    "StreamingSession",
    "StreamingSessionRegistry",
    "authenticate_websocket",
    "detect_input_format",
    "model_streaming_payload",
    "resolve_stream_input_format",
    "stream_transcription",
    "streaming_limits_payload",
]
