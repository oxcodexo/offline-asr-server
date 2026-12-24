from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx
import pytest

from asr_worker_vllm.audio import ChunkAudio
from asr_worker_vllm.config import WorkerConfig
from asr_worker_vllm.errors import (
    DeterministicInferenceError,
    RuntimeFailureError,
    WorkerError,
    WorkerStartupError,
    classify_runtime_exception,
    classify_vllm_http_error,
)
from asr_worker_vllm.parsing import AdapterOptions
from asr_worker_vllm.runtime import (
    DEFAULT_MAX_MODEL_LEN,
    OFFLINE_ENV,
    VLLM_INTERNAL_HOST,
    HttpVllmClient,
    VllmAudioLimits,
    VllmRuntime,
    VllmTranscriptionResult,
    build_vllm_environment,
    build_vllm_serve_command,
    configure_offline_environment,
    derive_vllm_audio_limits,
    effective_max_model_len,
)
from asr_worker_vllm.snapshot import SnapshotInfo
from tests.vllm_support import FakeVllmServer, FakeVllmState, write_vllm_snapshot


def make_config(tmp_path: Path, **overrides: Any) -> WorkerConfig:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    values: dict[str, Any] = {
        "model_id": "voxtral-mini-3b",
        "model_path": snapshot,
        "adapter": "voxtral-vllm",
        "internal_token": "internal-token",
    }
    values.update(overrides)
    return WorkerConfig(**values)


def make_chunk(chunk_id: str = "chunk-000") -> ChunkAudio:
    return ChunkAudio(
        id=chunk_id,
        start=0.0,
        end=1.0,
        duration=1.0,
        audio_bytes=b"RIFF-test-audio",
    )


def make_snapshot(
    tmp_path: Path, *, max_position_embeddings: int = 32_768
) -> SnapshotInfo:
    path = write_vllm_snapshot(tmp_path / "snapshot").resolve()
    return SnapshotInfo(
        path=path,
        adapter="voxtral-vllm",
        required_files=("config.json", "params.json", "tekken.json"),
        weight_files=(path / "consolidated.safetensors",),
        max_position_embeddings=max_position_embeddings,
    )


def test_offline_environment_is_forced_on() -> None:
    env = {key: "0" for key in OFFLINE_ENV}
    env["UNRELATED"] = "keep"

    configure_offline_environment(env)

    for key, expected in OFFLINE_ENV.items():
        assert env[key] == expected
        assert expected == "1"
    assert env["UNRELATED"] == "keep"
    assert {
        "HF_HUB_OFFLINE",
        "TRANSFORMERS_OFFLINE",
        "HF_HUB_DISABLE_TELEMETRY",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN",
        "HF_DATASETS_OFFLINE",
        "DO_NOT_TRACK",
        "VLLM_NO_USAGE_STATS",
        "VLLM_DO_NOT_TRACK",
    } <= set(OFFLINE_ENV)


def test_default_chunk_audio_limits_use_vllm_defaults() -> None:
    limits = derive_vllm_audio_limits(30.0)

    assert limits == VllmAudioLimits(
        clip_filesize_mb=25,
        decode_duration_s=600,
        decode_bytes=268_435_456,
    )


@pytest.mark.parametrize("chunk_seconds", [30.0, 600.0, 3600.0])
def test_audio_limits_cover_chunk_file_size_and_duration_with_margin(
    chunk_seconds: float,
) -> None:
    limits = derive_vllm_audio_limits(chunk_seconds)
    required_bytes = chunk_seconds * 16_000 * 2

    assert limits.clip_filesize_mb * 1_048_576 > required_bytes
    assert limits.decode_duration_s > chunk_seconds
    assert limits.decode_bytes >= limits.clip_filesize_mb * 1_048_576
    assert limits.decode_bytes >= required_bytes
    assert limits.clip_filesize_mb == max(25, limits.clip_filesize_mb)
    assert limits.decode_duration_s == max(600, limits.decode_duration_s)


def test_long_chunk_limits_are_raised_above_vllm_defaults() -> None:
    limits = derive_vllm_audio_limits(3_600.0)

    assert limits.clip_filesize_mb == 166
    assert limits.decode_duration_s == 5_430
    assert limits.decode_bytes == 2 * 166 * 1_048_576


@pytest.mark.parametrize(
    "value",
    [0, -1, float("nan"), float("inf"), float("-inf"), True, False],
)
def test_invalid_chunk_durations_are_rejected(value: object) -> None:
    with pytest.raises(ValueError, match="positive number"):
        derive_vllm_audio_limits(value)  # type: ignore[arg-type]


def test_vllm_environment_forces_offline_limits_and_preserves_base(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, chunk_max_seconds=3_600.0)
    base_env: Mapping[str, str] = {
        "HF_HUB_OFFLINE": "0",
        "VLLM_MAX_AUDIO_CLIP_FILESIZE_MB": "1",
        "KEEP_ME": "value",
    }

    env = build_vllm_environment(config, base_env=base_env)

    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["VLLM_MAX_AUDIO_CLIP_FILESIZE_MB"] == "166"
    assert env["VLLM_MAX_AUDIO_DECODE_DURATION_S"] == "5430"
    assert env["VLLM_MAX_AUDIO_DECODE_BYTES"] == str(2 * 166 * 1_048_576)
    assert env["KEEP_ME"] == "value"
    assert base_env["HF_HUB_OFFLINE"] == "0"


def test_effective_max_model_len_prefers_config_then_snapshot_then_default(
    tmp_path: Path,
) -> None:
    snapshot = make_snapshot(tmp_path, max_position_embeddings=40_960)
    configured = make_config(tmp_path, max_model_len=12_000)
    unconfigured = make_config(tmp_path)

    assert effective_max_model_len(configured, snapshot) == 12_000
    assert effective_max_model_len(unconfigured, snapshot) == 40_960
    assert effective_max_model_len(unconfigured) == DEFAULT_MAX_MODEL_LEN
    empty_snapshot = make_snapshot(tmp_path / "empty", max_position_embeddings=0)
    assert effective_max_model_len(unconfigured, empty_snapshot) == 32_768


def test_vllm_serve_command_derives_all_required_flags_from_config_and_snapshot(
    tmp_path: Path,
) -> None:
    snapshot = make_snapshot(tmp_path, max_position_embeddings=32_768)
    config = make_config(
        tmp_path,
        gpu_memory_utilization=0.55,
        tensor_parallel_size=2,
        vllm_port=8123,
    )

    command = build_vllm_serve_command(config, snapshot)

    assert command == [
        "vllm",
        "serve",
        str(config.model_path),
        "--served-model-name",
        "voxtral-mini-3b",
        "--tokenizer-mode",
        "mistral",
        "--config_format",
        "mistral",
        "--load_format",
        "mistral",
        "--gpu-memory-utilization",
        "0.55",
        "--tensor-parallel-size",
        "2",
        "--max-model-len",
        "32768",
        "--host",
        VLLM_INTERNAL_HOST,
        "--port",
        "8123",
    ]
    assert VLLM_INTERNAL_HOST == "127.0.0.1"


def test_vllm_serve_command_uses_adapter_option_max_model_len_override(
    tmp_path: Path,
) -> None:
    snapshot = make_snapshot(tmp_path, max_position_embeddings=32_768)
    config = make_config(tmp_path, max_model_len=16_384)

    command = build_vllm_serve_command(config, snapshot)

    max_index = command.index("--max-model-len")
    assert command[max_index + 1] == "16384"


def test_vllm_serve_command_defaults_max_model_len_without_snapshot(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)

    command = build_vllm_serve_command(config)

    max_index = command.index("--max-model-len")
    assert command[max_index + 1] == str(DEFAULT_MAX_MODEL_LEN)


class RecordingClient:
    def __init__(
        self,
        *,
        ready_responses: list[bool | Exception] | None = None,
        result: VllmTranscriptionResult | None = None,
        error: Exception | None = None,
    ) -> None:
        self.ready_responses = list(ready_responses or [True])
        self.result = result or VllmTranscriptionResult(
            text=" hello ", language="English"
        )
        self.error = error
        self.ready_calls = 0
        self.transcribe_calls: list[tuple[ChunkAudio, str | None, AdapterOptions]] = []
        self.closed = False

    def is_ready(self) -> bool:
        self.ready_calls += 1
        response = (
            self.ready_responses.pop(0)
            if len(self.ready_responses) > 1
            else self.ready_responses[0]
        )
        if isinstance(response, Exception):
            raise response
        return response

    def transcribe_chunk(
        self,
        chunk: ChunkAudio,
        *,
        language: str | None,
        options: AdapterOptions,
    ) -> VllmTranscriptionResult:
        self.transcribe_calls.append((chunk, language, options))
        if self.error is not None:
            raise self.error
        return self.result

    def close(self) -> None:
        self.closed = True


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_runtime_waits_for_readiness_and_treats_exceptions_as_not_ready() -> None:
    client = RecordingClient(
        ready_responses=[
            httpx.ConnectError("not listening"),
            False,
            True,
        ]
    )
    clock = FakeClock()
    runtime = VllmRuntime(
        client,
        poll_interval_seconds=2.0,
        clock=clock,
        sleep=clock.sleep,
    )

    runtime.wait_until_ready(timeout_seconds=10.0)

    assert client.ready_calls == 3
    assert clock.sleeps == [2.0, 2.0]


def test_runtime_startup_timeout_is_retryable_and_bounded() -> None:
    client = RecordingClient(ready_responses=[False])
    clock = FakeClock()
    runtime = VllmRuntime(
        client,
        poll_interval_seconds=2.0,
        clock=clock,
        sleep=clock.sleep,
    )

    with pytest.raises(WorkerStartupError, match="did not become ready within 5"):
        runtime.wait_until_ready(timeout_seconds=5.0)

    assert clock.sleeps == [2.0, 2.0, 1.0]
    assert client.ready_calls == 4


@pytest.mark.parametrize("timeout", [0.0, -1.0, float("nan"), float("inf")])
def test_runtime_rejects_non_positive_or_non_finite_startup_timeout(
    timeout: float,
) -> None:
    client = RecordingClient()
    runtime = VllmRuntime(client)

    with pytest.raises(WorkerStartupError, match="timeout"):
        runtime.wait_until_ready(timeout_seconds=timeout)

    assert client.ready_calls == 0


def test_runtime_is_ready_and_transcribe_close_delegate() -> None:
    client = RecordingClient(ready_responses=[ValueError("down")], error=None)
    runtime = VllmRuntime(client)
    chunk = make_chunk()
    options = AdapterOptions(batch_size=2, temperature=0.1)

    assert runtime.is_ready() is False
    result = runtime.transcribe_chunk(chunk, language="fr", options=options)
    assert result == VllmTranscriptionResult(text=" hello ", language="English")
    assert client.transcribe_calls == [(chunk, "fr", options)]
    runtime.close()
    assert client.closed is True


def test_http_client_reads_health_and_sends_multipart_transcription(
    tmp_path: Path,
) -> None:
    state = FakeVllmState(
        handler=lambda call: (
            200,
            {"text": f" transcript {call.filename} ", "language": "French"},
        )
    )
    with FakeVllmServer(state) as server:
        client = HttpVllmClient(
            base_url=server.url,
            model_name="voxtral-mini-3b",
            timeout=5.0,
        )
        try:
            assert client.is_ready() is True
            result = client.transcribe_chunk(
                make_chunk("chunk-001"),
                language="fr",
                options=AdapterOptions(
                    temperature=0.25,
                    prompt="voice memo",
                    max_completion_tokens=128,
                ),
            )
            minimal = client.transcribe_chunk(
                make_chunk("chunk-002"),
                language=None,
                options=AdapterOptions(),
            )
        finally:
            client.close()

        assert result == VllmTranscriptionResult(
            text=" transcript chunk-001.wav ", language="French"
        )
        assert minimal == VllmTranscriptionResult(
            text=" transcript chunk-002.wav ", language="French"
        )
        server.wait_for_calls(2)

    first, second = state.calls
    assert first.model == "voxtral-mini-3b"
    assert first.response_format == "verbose_json"
    assert first.language == "fr"
    assert first.temperature == "0.25"
    assert first.prompt == "voice memo"
    assert first.max_completion_tokens == "128"
    assert first.filename == "chunk-001.wav"
    assert first.content_type == "audio/wav"
    assert first.audio_bytes == b"RIFF-test-audio"

    assert second.model == "voxtral-mini-3b"
    assert second.response_format == "verbose_json"
    assert second.language is None
    assert second.temperature is None
    assert second.prompt is None
    assert second.max_completion_tokens is None
    assert second.filename == "chunk-002.wav"


def test_http_client_health_is_false_on_unhealthy_or_connection_error() -> None:
    state = FakeVllmState(health_status=503)
    with FakeVllmServer(state) as server:
        client = HttpVllmClient(base_url=server.url, model_name="voxtral-mini-3b")
        try:
            assert client.is_ready() is False
        finally:
            client.close()

    def failing_request(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused")

    mock_client = httpx.Client(transport=httpx.MockTransport(failing_request))
    client = HttpVllmClient(
        base_url="http://127.0.0.1:1",
        model_name="voxtral-mini-3b",
        client=mock_client,
    )
    try:
        assert client.is_ready() is False
    finally:
        client.close()


@pytest.mark.parametrize(
    ("status_code", "body", "expected_type", "expected_code", "retryable"),
    [
        (200, {"text": "hello", "language": "French"}, None, None, None),
        (400, {"error": "bad"}, DeterministicInferenceError, "inference_invalid", False),
        (404, {"error": "bad"}, DeterministicInferenceError, "inference_invalid", False),
        (409, {"error": "bad"}, DeterministicInferenceError, "inference_invalid", False),
        (410, {"error": "bad"}, DeterministicInferenceError, "inference_invalid", False),
        (415, {"error": "bad"}, DeterministicInferenceError, "inference_invalid", False),
        (422, {"error": "bad"}, DeterministicInferenceError, "inference_invalid", False),
        (401, {"error": "bad"}, RuntimeFailureError, "inference_failed", True),
        (403, {"error": "bad"}, RuntimeFailureError, "inference_failed", True),
        (408, {"error": "timeout"}, RuntimeFailureError, "inference_failed", True),
        (429, {"error": "busy"}, RuntimeFailureError, "inference_failed", True),
        (500, {"error": "boom"}, RuntimeFailureError, "inference_failed", True),
        (503, {"error": "unavailable"}, RuntimeFailureError, "inference_failed", True),
        (
            500,
            {"error": "CUDA out of memory"},
            RuntimeFailureError,
            "out_of_memory",
            True,
        ),
        (
            400,
            {"error": "OutOfMemoryError"},
            RuntimeFailureError,
            "out_of_memory",
            True,
        ),
    ],
)
def test_http_client_classifies_vllm_http_responses(
    status_code: int,
    body: dict[str, object],
    expected_type: type[WorkerError] | None,
    expected_code: str | None,
    retryable: bool | None,
) -> None:
    def transport_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status_code=status_code, json=body)

    client = HttpVllmClient(
        base_url="http://127.0.0.1:8000",
        model_name="voxtral-mini-3b",
        client=httpx.Client(transport=httpx.MockTransport(transport_handler)),
    )
    try:
        if expected_type is None:
            result = client.transcribe_chunk(
                make_chunk(), language=None, options=AdapterOptions()
            )
            assert result == VllmTranscriptionResult(
                text="hello", language="French"
            )
            return
        with pytest.raises(expected_type) as excinfo:
            client.transcribe_chunk(
                make_chunk(), language=None, options=AdapterOptions()
            )
        assert excinfo.value.code == expected_code
        expected_status = 422 if expected_code == "inference_invalid" else 503
        assert excinfo.value.status_code == expected_status
        assert excinfo.value.retryable is retryable
        assert "CUDA out of memory" not in str(excinfo.value)
        assert "OutOfMemoryError" not in str(excinfo.value)
    finally:
        client.close()


@pytest.mark.parametrize(
    ("exception", "message"),
    [
        (httpx.ReadTimeout("slow"), "timed out"),
        (httpx.ConnectError("refused"), "unavailable"),
    ],
)
def test_http_client_maps_transport_failures_to_retryable_errors(
    exception: Exception, message: str
) -> None:
    def transport_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(200, json={"status": "ok"})
        raise exception

    client = HttpVllmClient(
        base_url="http://127.0.0.1:8000",
        model_name="voxtral-mini-3b",
        client=httpx.Client(transport=httpx.MockTransport(transport_handler)),
    )
    try:
        assert client.is_ready() is True
        with pytest.raises(RuntimeFailureError, match=message) as excinfo:
            client.transcribe_chunk(
                make_chunk(), language=None, options=AdapterOptions()
            )
    finally:
        client.close()

    assert excinfo.value.status_code == 503
    assert excinfo.value.retryable is True


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, text="not json"),
        httpx.Response(200, json=["not", "an", "object"]),
        httpx.Response(200, json={"language": "English"}),
        httpx.Response(200, json={"text": 123, "language": "English"}),
    ],
)
def test_http_client_rejects_invalid_transcription_response(
    response: httpx.Response,
) -> None:
    def transport_handler(_request: httpx.Request) -> httpx.Response:
        return response

    client = HttpVllmClient(
        base_url="http://127.0.0.1:8000",
        model_name="voxtral-mini-3b",
        client=httpx.Client(transport=httpx.MockTransport(transport_handler)),
    )
    try:
        with pytest.raises(RuntimeFailureError, match="invalid transcription response"):
            client.transcribe_chunk(
                make_chunk(), language=None, options=AdapterOptions()
            )
    finally:
        client.close()


def test_vllm_http_http_error_classification_helper() -> None:
    assert isinstance(classify_vllm_http_error(422, "{}"), DeterministicInferenceError)
    assert isinstance(classify_vllm_http_error(503, "{}"), RuntimeFailureError)
    assert classify_vllm_http_error(503, "CUDA out of memory").code == "out_of_memory"
    assert classify_vllm_http_error(422, "CUDA out of memory").retryable is True


@pytest.mark.parametrize(
    ("exception", "error_type", "status_code", "code", "retryable"),
    [
        (
            ValueError("bad input"),
            DeterministicInferenceError,
            422,
            "inference_invalid",
            False,
        ),
        (
            TypeError("bad input"),
            DeterministicInferenceError,
            422,
            "inference_invalid",
            False,
        ),
        (RuntimeError("CUDA exploded"), RuntimeFailureError, 503, "inference_failed", True),
        (RuntimeError("CUDA out of memory"), RuntimeFailureError, 503, "out_of_memory", True),
        (MemoryError("oom"), RuntimeFailureError, 503, "out_of_memory", True),
    ],
)
def test_runtime_exception_classification(
    exception: Exception,
    error_type: type[WorkerError],
    status_code: int,
    code: str,
    retryable: bool,
) -> None:
    error = classify_runtime_exception(exception)

    assert isinstance(error, error_type)
    assert error.status_code == status_code
    assert error.code == code
    assert error.retryable is retryable
    assert "CUDA exploded" not in error.message


def test_runtime_exception_classification_handles_oom_name_and_passthrough() -> None:
    FakeOutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})
    error = classify_runtime_exception(FakeOutOfMemoryError("stop"))

    assert error.code == "out_of_memory"
    assert error.retryable is True

    existing = DeterministicInferenceError("rejected")
    assert classify_runtime_exception(existing) is existing
