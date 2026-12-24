"""Internal vLLM serve command/env derivation and loopback HTTP runtime."""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from typing import Protocol

import httpx

from asr_worker_vllm.audio import ChunkAudio
from asr_worker_vllm.config import WorkerConfig
from asr_worker_vllm.errors import (
    RuntimeFailureError,
    WorkerStartupError,
    classify_vllm_http_error,
)
from asr_worker_vllm.parsing import AdapterOptions
from asr_worker_vllm.snapshot import SnapshotInfo

VLLM_INTERNAL_HOST = "127.0.0.1"
DEFAULT_MAX_MODEL_LEN = 32_768
BYTES_PER_SECOND_16K_MONO_16BIT = 16_000 * 2
DEFAULT_VLLM_CLIP_FILESIZE_MB = 25
DEFAULT_VLLM_DECODE_DURATION_S = 600
DEFAULT_VLLM_DECODE_BYTES = 256 * 1024 * 1024
DEFAULT_VLLM_HEALTH_TIMEOUT_SECONDS = 2.0
DEFAULT_VLLM_POLL_INTERVAL_SECONDS = 0.25

OFFLINE_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "HF_DATASETS_OFFLINE": "1",
    "DO_NOT_TRACK": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_DO_NOT_TRACK": "1",
}


@dataclass(frozen=True)
class VllmAudioLimits:
    clip_filesize_mb: int
    decode_duration_s: int
    decode_bytes: int


@dataclass(frozen=True)
class VllmTranscriptionResult:
    text: str
    language: str | None


class VllmClient(Protocol):
    def is_ready(self) -> bool: ...

    def transcribe_chunk(
        self,
        chunk: ChunkAudio,
        *,
        language: str | None,
        options: AdapterOptions,
    ) -> VllmTranscriptionResult: ...

    def close(self) -> None: ...


class VllmRuntimeLike(Protocol):
    def wait_until_ready(self, *, timeout_seconds: float) -> None: ...

    def is_ready(self) -> bool: ...

    def transcribe_chunk(
        self,
        chunk: ChunkAudio,
        *,
        language: str | None,
        options: AdapterOptions,
    ) -> VllmTranscriptionResult: ...

    def close(self) -> None: ...


def configure_offline_environment(
    env: MutableMapping[str, str] | None = None,
) -> None:
    """Force offline and telemetry-disabling settings for vLLM and HF libraries."""

    target = os.environ if env is None else env
    for key, value in OFFLINE_ENV.items():
        target[key] = value


def derive_vllm_audio_limits(max_chunk_seconds: float) -> VllmAudioLimits:
    """Derive audio size/duration limits with a safety margin above one chunk."""

    if (
        isinstance(max_chunk_seconds, bool)
        or not isinstance(max_chunk_seconds, (int, float))
        or not math.isfinite(float(max_chunk_seconds))
        or float(max_chunk_seconds) <= 0
    ):
        raise ValueError("max_chunk_seconds must be a positive number")
    seconds = float(max_chunk_seconds)
    required_bytes = seconds * BYTES_PER_SECOND_16K_MONO_16BIT
    with_margin_mb = math.ceil((required_bytes * 1.5 + 1_048_576) / 1_048_576)
    clip_filesize_mb = max(DEFAULT_VLLM_CLIP_FILESIZE_MB, with_margin_mb)
    decode_duration_s = max(
        DEFAULT_VLLM_DECODE_DURATION_S,
        math.ceil(seconds * 1.5) + 30,
    )
    decode_bytes = max(
        DEFAULT_VLLM_DECODE_BYTES,
        clip_filesize_mb * 1_048_576 * 2,
    )
    return VllmAudioLimits(
        clip_filesize_mb=clip_filesize_mb,
        decode_duration_s=decode_duration_s,
        decode_bytes=decode_bytes,
    )


def build_vllm_environment(
    config: WorkerConfig,
    *,
    base_env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Build the environment for the child ``vllm serve`` process."""

    env = dict(os.environ if base_env is None else base_env)
    configure_offline_environment(env)
    limits = derive_vllm_audio_limits(config.chunk_max_seconds)
    env["VLLM_MAX_AUDIO_CLIP_FILESIZE_MB"] = str(limits.clip_filesize_mb)
    env["VLLM_MAX_AUDIO_DECODE_DURATION_S"] = str(limits.decode_duration_s)
    env["VLLM_MAX_AUDIO_DECODE_BYTES"] = str(limits.decode_bytes)
    return env


def effective_max_model_len(
    config: WorkerConfig, snapshot: SnapshotInfo | None = None
) -> int:
    if config.max_model_len is not None:
        return config.max_model_len
    if snapshot is not None and snapshot.max_position_embeddings > 0:
        return snapshot.max_position_embeddings
    return DEFAULT_MAX_MODEL_LEN


def build_vllm_serve_command(
    config: WorkerConfig, snapshot: SnapshotInfo | None = None
) -> list[str]:
    """Derive the internal loopback vLLM ``serve`` command from config/snapshot."""

    max_model_len = effective_max_model_len(config, snapshot)
    return [
        "vllm",
        "serve",
        str(config.model_path),
        "--served-model-name",
        config.model_id,
        "--tokenizer-mode",
        "mistral",
        "--config_format",
        "mistral",
        "--load_format",
        "mistral",
        "--gpu-memory-utilization",
        str(float(config.gpu_memory_utilization)),
        "--tensor-parallel-size",
        str(config.tensor_parallel_size),
        "--max-model-len",
        str(max_model_len),
        "--host",
        VLLM_INTERNAL_HOST,
        "--port",
        str(config.vllm_port),
    ]


class HttpVllmClient:
    """Synchronous HTTP client for the loopback vLLM OpenAI transcription API."""

    def __init__(
        self,
        *,
        base_url: str,
        model_name: str,
        timeout: float = 300.0,
        health_timeout: float = DEFAULT_VLLM_HEALTH_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model_name = model_name
        self._timeout = timeout
        self._health_timeout = health_timeout
        self._client = client if client is not None else httpx.Client()

    def is_ready(self) -> bool:
        try:
            response = self._client.get(
                f"{self._base_url}/health",
                timeout=self._health_timeout,
            )
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    def transcribe_chunk(
        self,
        chunk: ChunkAudio,
        *,
        language: str | None,
        options: AdapterOptions,
    ) -> VllmTranscriptionResult:
        data: dict[str, str] = {
            "model": self._model_name,
            "response_format": "verbose_json",
        }
        if language is not None:
            data["language"] = language
        if options.temperature is not None:
            data["temperature"] = str(options.temperature)
        if options.prompt is not None:
            data["prompt"] = options.prompt
        if options.max_completion_tokens is not None:
            data["max_completion_tokens"] = str(options.max_completion_tokens)
        files = {
            "file": (f"{chunk.id}.wav", chunk.audio_bytes, "audio/wav"),
        }
        try:
            response = self._client.post(
                f"{self._base_url}/v1/audio/transcriptions",
                data=data,
                files=files,
                timeout=self._timeout,
            )
        except httpx.TimeoutException:
            raise RuntimeFailureError(
                "The internal vLLM transcription request timed out."
            ) from None
        except httpx.HTTPError:
            raise RuntimeFailureError(
                "The internal vLLM server is unavailable."
            ) from None
        if not 200 <= response.status_code < 300:
            raise classify_vllm_http_error(response.status_code, response.text)
        try:
            payload = response.json()
        except ValueError:
            raise RuntimeFailureError(
                "The internal vLLM server returned an invalid transcription response."
            ) from None
        if not isinstance(payload, dict):
            raise RuntimeFailureError(
                "The internal vLLM server returned an invalid transcription response."
            )
        text = payload.get("text")
        if not isinstance(text, str):
            raise RuntimeFailureError(
                "The internal vLLM server returned an invalid transcription response."
            )
        raw_language = payload.get("language")
        return VllmTranscriptionResult(
            text=text,
            language=raw_language if isinstance(raw_language, str) else None,
        )

    def close(self) -> None:
        self._client.close()


class VllmRuntime:
    """Worker runtime wrapper around an internal vLLM client with ready waits."""

    def __init__(
        self,
        client: VllmClient,
        *,
        poll_interval_seconds: float = DEFAULT_VLLM_POLL_INTERVAL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._client = client
        self._poll_interval_seconds = poll_interval_seconds
        self._clock = clock
        self._sleep = sleep

    def is_ready(self) -> bool:
        try:
            return bool(self._client.is_ready())
        except Exception:
            return False

    def wait_until_ready(self, *, timeout_seconds: float) -> None:
        if timeout_seconds <= 0 or not math.isfinite(timeout_seconds):
            raise WorkerStartupError(
                "vLLM startup timeout must be a positive number of seconds"
            )
        deadline = self._clock() + timeout_seconds
        while True:
            if self.is_ready():
                return
            remaining = deadline - self._clock()
            if remaining <= 0:
                raise WorkerStartupError(
                    "internal vLLM server did not become ready within "
                    f"{timeout_seconds:g} seconds"
                )
            self._sleep(min(self._poll_interval_seconds, remaining))

    def transcribe_chunk(
        self,
        chunk: ChunkAudio,
        *,
        language: str | None,
        options: AdapterOptions,
    ) -> VllmTranscriptionResult:
        return self._client.transcribe_chunk(
            chunk,
            language=language,
            options=options,
        )

    def close(self) -> None:
        self._client.close()


__all__ = [
    "DEFAULT_MAX_MODEL_LEN",
    "DEFAULT_VLLM_DECODE_BYTES",
    "DEFAULT_VLLM_DECODE_DURATION_S",
    "DEFAULT_VLLM_CLIP_FILESIZE_MB",
    "HttpVllmClient",
    "OFFLINE_ENV",
    "VLLM_INTERNAL_HOST",
    "VllmAudioLimits",
    "VllmClient",
    "VllmRuntime",
    "VllmRuntimeLike",
    "VllmTranscriptionResult",
    "build_vllm_environment",
    "build_vllm_serve_command",
    "configure_offline_environment",
    "derive_vllm_audio_limits",
    "effective_max_model_len",
]
