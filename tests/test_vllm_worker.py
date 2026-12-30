from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from asr_worker_vllm.app import create_worker_app
from asr_worker_vllm.config import WorkerConfig
from asr_worker_vllm.errors import (
    RuntimeFailureError,
    SnapshotValidationError,
    WorkerStartupError,
)
from asr_worker_vllm.logging_setup import configure_logging
from asr_worker_vllm.runtime import VllmTranscriptionResult
from tests.vllm_support import (
    FakeVllmServer,
    FakeVllmState,
    VllmCall,
    write_chunk_wav,
    write_vllm_snapshot,
)

TOKEN = "vllm-test-internal-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


@dataclass
class RuntimeCall:
    chunk_id: str
    language: str | None
    options: Any


@dataclass
class RecordingRuntime:
    ready: bool = True
    wait_error: Exception | None = None
    transcribe_error: Exception | None = None
    results: dict[str, VllmTranscriptionResult] = field(default_factory=dict)
    wait_calls: list[float] = field(default_factory=list)
    calls: list[RuntimeCall] = field(default_factory=list)
    close_count: int = 0

    def wait_until_ready(self, *, timeout_seconds: float) -> None:
        self.wait_calls.append(timeout_seconds)
        if self.wait_error is not None:
            raise self.wait_error

    def is_ready(self) -> bool:
        return self.ready

    def transcribe_chunk(
        self,
        chunk: Any,
        *,
        language: str | None,
        options: Any,
    ) -> VllmTranscriptionResult:
        self.calls.append(
            RuntimeCall(chunk_id=chunk.id, language=language, options=options)
        )
        if self.transcribe_error is not None:
            raise self.transcribe_error
        return self.results.get(
            chunk.id,
            VllmTranscriptionResult(
                text=f" transcript {chunk.id} ", language="English"
            ),
        )

    def close(self) -> None:
        self.close_count += 1


def make_config(tmp_path: Path, **overrides: Any) -> WorkerConfig:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    values: dict[str, Any] = {
        "model_id": "voxtral-mini-3b",
        "model_path": snapshot,
        "adapter": "voxtral-vllm",
        "internal_token": TOKEN,
        "gpu_id": 1,
        "gpu_memory_utilization": 0.25,
        "batch_size": 8,
        "worker_id": "worker-vllm-test",
    }
    values.update(overrides)
    return WorkerConfig(**values)


def transcribe_payload(
    config: WorkerConfig,
    chunks: list[dict[str, Any]],
    *,
    request_id: str = "worker-test-request",
    model_id: str | None = None,
    model_path: str | None = None,
    language: str | None = None,
    adapter_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "model": {
            "id": model_id or config.model_id,
            "path": model_path or str(config.model_path),
        },
        "chunks": chunks,
        "options": {
            "language": language,
            "adapter_options": adapter_options or {},
        },
    }


def chunk_entry(chunk_id: str, path: Path, start: float, end: float) -> dict[str, Any]:
    return {"id": chunk_id, "path": str(path), "start": start, "end": end}


def test_startup_validates_snapshot_and_waits_for_internal_vllm(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, vllm_startup_timeout_seconds=123.0)
    runtime = RecordingRuntime()

    app = create_worker_app(config, runtime=runtime)

    assert runtime.wait_calls == [123.0]
    assert app.state.worker_config is config
    assert app.state.snapshot.path == config.model_path.resolve()
    assert app.state.snapshot.max_position_embeddings == 32_768
    assert app.state.runtime is runtime


def test_startup_fails_clearly_for_invalid_snapshot_before_readiness_wait(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    (config.model_path / "tekken.json").unlink()
    runtime = RecordingRuntime()

    with pytest.raises(SnapshotValidationError, match="tekken.json") as excinfo:
        create_worker_app(config, runtime=runtime)

    assert excinfo.value.code == "invalid_snapshot"
    assert excinfo.value.status_code == 422
    assert excinfo.value.retryable is False
    assert runtime.wait_calls == []
    assert runtime.close_count == 0


def test_invalid_snapshot_fails_before_constructing_internal_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path)
    (config.model_path / "tekken.json").unlink()

    def fail_client(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("internal vLLM client must not be constructed")

    monkeypatch.setattr("asr_worker_vllm.app.HttpVllmClient", fail_client)

    with pytest.raises(SnapshotValidationError, match="tekken.json"):
        create_worker_app(config)


def test_startup_readiness_failure_is_retryable_and_clear(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime(
        wait_error=WorkerStartupError(
            "internal vLLM server did not become ready within 30 seconds"
        )
    )

    with pytest.raises(WorkerStartupError, match="did not become ready") as excinfo:
        create_worker_app(config, runtime=runtime)

    assert excinfo.value.code == "startup_failed"
    assert excinfo.value.status_code == 503
    assert excinfo.value.retryable is True
    assert runtime.close_count == 0


def test_internal_runtime_closes_when_startup_readiness_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = make_config(tmp_path, vllm_startup_timeout_seconds=0.01)
    clients: list[Any] = []

    class UnreadyClient:
        def __init__(self, **_kwargs: Any) -> None:
            self.close_count = 0
            clients.append(self)

        def is_ready(self) -> bool:
            return False

        def transcribe_chunk(
            self, chunk: Any, *, language: str | None, options: Any
        ) -> VllmTranscriptionResult:
            raise AssertionError("transcribe_chunk must not be called")

        def close(self) -> None:
            self.close_count += 1

    monkeypatch.setattr("asr_worker_vllm.app.HttpVllmClient", UnreadyClient)

    with pytest.raises(WorkerStartupError, match="did not become ready"):
        create_worker_app(config)

    assert len(clients) == 1
    assert clients[0].close_count == 1


def test_startup_wraps_unexpected_readiness_failure_in_retryable_error(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime(wait_error=RuntimeError("probe exploded"))

    with pytest.raises(WorkerStartupError, match="probe exploded") as excinfo:
        create_worker_app(config, runtime=runtime)

    assert excinfo.value.code == "startup_failed"
    assert excinfo.value.retryable is True


def test_default_runtime_waits_for_loopback_fake_vllm_and_closes_on_shutdown(
    tmp_path: Path,
) -> None:
    with FakeVllmServer() as server:
        config = make_config(
            tmp_path,
            vllm_port=server.port,
            vllm_startup_timeout_seconds=2.0,
        )
        app = create_worker_app(config)

        with TestClient(app) as client:
            health = client.get("/health", headers=HEADERS)

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": "0.1.0"}


def test_health_and_capabilities_require_internal_token(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    app = create_worker_app(config, runtime=RecordingRuntime())

    with TestClient(app) as client:
        for path in ("/health", "/capabilities"):
            missing = client.get(path)
            assert missing.status_code == 401
            assert missing.json()["error"]["code"] == "unauthorized"
            assert missing.json()["error"]["retryable"] is False

            wrong = client.get(path, headers={"Authorization": "Bearer wrong"})
            assert wrong.status_code == 401

        health = client.get("/health", headers=HEADERS)
        capabilities = client.get("/capabilities", headers=HEADERS)
        transcribe_unauthorized = client.post("/transcribe", json={})

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": "0.1.0"}
    assert capabilities.status_code == 200
    assert capabilities.json() == {
        "worker": "vllm",
        "version": "0.1.0",
        "adapters": ["voxtral-vllm"],
        "supports_segments": True,
        "supports_language": True,
        "capabilities": {
            "segments": True,
            "word_timestamps": False,
            "diarization": False,
            "translation": False,
            "speech_translation_targets": [],
            "language_detection": False,
            "prompt_support": True,
            "streaming": False,
            "alignment": False,
            "refinement": False,
            "vocal_isolation": False,
            "dictation_readiness": False,
        },
        "languages": [],
    }
    assert transcribe_unauthorized.status_code == 401


def test_health_reflects_internal_vllm_readiness(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime()
    app = create_worker_app(config, runtime=runtime)
    runtime.ready = False

    with TestClient(app) as client:
        unhealthy = client.get("/health", headers=HEADERS)
        runtime.ready = True
        healthy = client.get("/health", headers=HEADERS)

    assert unhealthy.status_code == 503
    assert unhealthy.json()["error"]["code"] == "unhealthy"
    assert unhealthy.json()["error"]["retryable"] is True
    assert unhealthy.json()["error"]["message"] == (
        "The internal vLLM server is not ready or has stopped."
    )
    assert healthy.status_code == 200


def test_transcribe_integrates_with_loopback_vllm_and_normalizes_chunks(
    tmp_path: Path,
) -> None:
    def handler(call: VllmCall) -> tuple[int, dict[str, Any]]:
        if call.filename == "chunk-000.wav":
            return 200, {
                "text": "  cafe\u0301 <|im_end|>  maison  ",
                "language": "French",
            }
        return 200, {"text": "<asr_text> <|im_start|>  ", "language": "English"}

    state = FakeVllmState(handler=handler)
    with FakeVllmServer(state) as server:
        config = make_config(
            tmp_path,
            vllm_port=server.port,
            vllm_startup_timeout_seconds=2.0,
        )
        app = create_worker_app(config)
        first = write_chunk_wav(tmp_path / "chunk-000.wav", 0.5)
        second = write_chunk_wav(tmp_path / "chunk-001.wav", 2.0)
        payload = transcribe_payload(
            config,
            [
                chunk_entry("chunk-000", first, 0.0, 0.5),
                chunk_entry("chunk-001", second, 2.0, 4.0),
            ],
            request_id="real-request-1",
            language="French",
            adapter_options={
                "batch_size": 1,
                "temperature": 0.25,
                "prompt": "names",
                "max_completion_tokens": 64,
            },
        )

        with TestClient(app) as client:
            response = client.post("/transcribe", json=payload, headers=HEADERS)

        server.wait_for_calls(2)
        assert state.calls

    assert response.status_code == 200, response.text
    assert response.headers["X-Request-ID"] == "real-request-1"
    assert response.json() == {
        "request_id": "real-request-1",
        "model_id": "voxtral-mini-3b",
        "language": "fr",
        "chunks": [
            {"id": "chunk-000", "text": "caf\u00e9 maison", "language": "fr"},
            {"id": "chunk-001", "text": "", "language": "en"},
        ],
    }
    calls_by_name = {
        call.filename: call for call in state.calls if call.filename is not None
    }
    assert set(calls_by_name) == {"chunk-000.wav", "chunk-001.wav"}
    for name, chunk_path in (
        ("chunk-000.wav", first),
        ("chunk-001.wav", second),
    ):
        call = calls_by_name[name]
        assert call.model == "voxtral-mini-3b"
        assert call.response_format == "verbose_json"
        assert call.language == "fr"
        assert call.temperature == "0.25"
        assert call.prompt == "names"
        assert call.max_completion_tokens == "64"
        assert call.content_type == "audio/wav"
        assert call.audio_bytes == chunk_path.read_bytes()


def test_top_level_prompt_and_temperature_forward_to_vllm_adapter_options(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime()
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    payload = transcribe_payload(
        config,
        [chunk_entry("chunk-000", audio, 0.0, 1.0)],
        language="French",
        adapter_options={"prompt": "old hint", "temperature": 0.9},
    )
    payload["options"]["prompt"] = "new hint"
    payload["options"]["temperature"] = 0.4

    with TestClient(app) as client:
        response = client.post("/transcribe", json=payload, headers=HEADERS)

    assert response.status_code == 200, response.text
    assert len(runtime.calls) == 1
    options = runtime.calls[0].options
    assert options.prompt == "new hint"
    assert options.temperature == 0.4


def test_top_level_temperature_outside_contract_range_is_rejected(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime()
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    payload = transcribe_payload(
        config,
        [chunk_entry("chunk-000", audio, 0.0, 1.0)],
    )
    payload["options"]["temperature"] = 1.5

    with TestClient(app) as client:
        response = client.post("/transcribe", json=payload, headers=HEADERS)

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"
    assert runtime.calls == []


def test_transcribe_rejects_model_mismatches_and_accepts_equivalent_path(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime()
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    chunks = [chunk_entry("chunk-000", audio, 0.0, 1.0)]

    equivalent_path = str(config.model_path / ".." / config.model_path.name)
    with TestClient(app) as client:
        bad_id = client.post(
            "/transcribe",
            json=transcribe_payload(config, chunks, model_id="other-model"),
            headers=HEADERS,
        )
        bad_path = client.post(
            "/transcribe",
            json=transcribe_payload(
                config, chunks, model_path=str(tmp_path / "other-snapshot")
            ),
            headers=HEADERS,
        )
        accepted = client.post(
            "/transcribe",
            json=transcribe_payload(config, chunks, model_path=equivalent_path),
            headers=HEADERS,
        )

    assert bad_id.status_code == 422
    assert bad_id.json()["error"]["code"] == "model_mismatch"
    assert bad_id.json()["error"]["retryable"] is False
    assert bad_path.status_code == 422
    assert bad_path.json()["error"]["code"] == "model_mismatch"
    assert accepted.status_code == 200
    assert len(runtime.calls) == 1


def test_transcribe_validates_chunk_list_shape(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime()
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)

    cases = [
        [
            chunk_entry("chunk-000", audio, 0.0, 1.0),
            chunk_entry("chunk-000", audio, 1.0, 2.0),
        ],
        [chunk_entry("chunk-000", audio, 1.0, 1.0)],
        [
            chunk_entry("chunk-001", audio, 2.0, 3.0),
            chunk_entry("chunk-000", audio, 0.0, 1.0),
        ],
        [
            chunk_entry("chunk-000", audio, 0.0, 2.0),
            chunk_entry("chunk-001", audio, 1.0, 3.0),
        ],
    ]
    with TestClient(app) as client:
        responses = [
            client.post(
                "/transcribe",
                json=transcribe_payload(config, chunks),
                headers=HEADERS,
            )
            for chunks in cases
        ]

    for response in responses:
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "invalid_request"
        assert response.json()["error"]["retryable"] is False
    assert runtime.calls == []


def test_transcribe_validates_wave_shape_and_duration(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime()
    app = create_worker_app(config, runtime=runtime)
    wrong_rate = write_chunk_wav(tmp_path / "wrong-rate.wav", 1.0, sample_rate=44_100)
    stereo = write_chunk_wav(tmp_path / "stereo.wav", 1.0, channels=2)
    eight_bit = write_chunk_wav(tmp_path / "eight-bit.wav", 1.0, sample_width=1)
    mismatched = write_chunk_wav(tmp_path / "mismatched.wav", 2.0)
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"not a wave file")
    missing = tmp_path / "missing.wav"

    cases = [
        (wrong_rate, 0.0, 1.0, "16 kHz"),
        (stereo, 0.0, 1.0, "mono"),
        (eight_bit, 0.0, 1.0, "16-bit"),
        (mismatched, 0.0, 1.0, "duration"),
        (corrupt, 0.0, 1.0, "valid WAV"),
        (missing, 0.0, 1.0, "does not exist"),
    ]
    with TestClient(app) as client:
        for index, (path, start, end, message) in enumerate(cases):
            response = client.post(
                "/transcribe",
                json=transcribe_payload(
                    config,
                    [chunk_entry(f"chunk-{index:03d}", path, start, end)],
                ),
                headers=HEADERS,
            )
            assert response.status_code == 422, (index, response.text)
            assert response.json()["error"]["code"] == "invalid_audio"
            assert response.json()["error"]["retryable"] is False
            assert message in response.json()["error"]["message"]
    assert runtime.calls == []


def test_transcribe_rejects_invalid_language_and_adapter_options(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime()
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    chunks = [chunk_entry("chunk-000", audio, 0.0, 1.0)]

    with TestClient(app) as client:
        bad_language = client.post(
            "/transcribe",
            json=transcribe_payload(config, chunks, language="english!"),
            headers=HEADERS,
        )
        unsupported = client.post(
            "/transcribe",
            json=transcribe_payload(config, chunks, language="ru"),
            headers=HEADERS,
        )
        bad_options = client.post(
            "/transcribe",
            json=transcribe_payload(config, chunks, adapter_options={"nope": 1}),
            headers=HEADERS,
        )
        bad_temperature = client.post(
            "/transcribe",
            json=transcribe_payload(
                config, chunks, adapter_options={"temperature": 3.0}
            ),
            headers=HEADERS,
        )

    assert bad_language.status_code == 422
    assert bad_language.json()["error"]["code"] == "invalid_language"
    assert unsupported.status_code == 422
    assert unsupported.json()["error"]["code"] == "unsupported_language"
    assert bad_options.status_code == 422
    assert bad_options.json()["error"]["code"] == "invalid_adapter_options"
    assert bad_temperature.status_code == 422
    assert bad_temperature.json()["error"]["code"] == "invalid_adapter_options"
    assert runtime.calls == []


def test_request_shape_validation_uses_normalized_error_envelope(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    app = create_worker_app(config, runtime=RecordingRuntime())

    with TestClient(app) as client:
        invalid = client.post(
            "/transcribe",
            json={"request_id": "r", "model": {"id": config.model_id}},
            headers=HEADERS,
        )
        not_found = client.get("/missing", headers=HEADERS)

    assert invalid.status_code == 422
    assert invalid.json()["error"]["code"] == "invalid_request"
    assert invalid.json()["error"]["retryable"] is False
    assert not_found.status_code == 404
    assert not_found.json()["error"]["code"] == "not_found"
    assert not_found.json()["error"]["retryable"] is False


@pytest.mark.parametrize(
    ("status_code", "body", "expected_status", "code", "retryable"),
    [
        (
            422,
            {"error": "bad request"},
            422,
            "inference_invalid",
            False,
        ),
        (
            400,
            {"error": "bad input"},
            422,
            "inference_invalid",
            False,
        ),
        (
            500,
            {"error": "CUDA exploded"},
            503,
            "inference_failed",
            True,
        ),
        (
            503,
            {"error": "CUDA out of memory"},
            503,
            "out_of_memory",
            True,
        ),
    ],
)
def test_transcribe_classifies_vllm_http_errors_in_response(
    tmp_path: Path,
    status_code: int,
    body: dict[str, str],
    expected_status: int,
    code: str,
    retryable: bool,
) -> None:
    state = FakeVllmState(handler=lambda _call: (status_code, body))
    with FakeVllmServer(state) as server:
        config = make_config(
            tmp_path,
            vllm_port=server.port,
            vllm_startup_timeout_seconds=2.0,
        )
        app = create_worker_app(config)
        audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
        payload = transcribe_payload(
            config, [chunk_entry("chunk-000", audio, 0.0, 1.0)]
        )

        with TestClient(app) as client:
            response = client.post("/transcribe", json=payload, headers=HEADERS)

    assert response.status_code == expected_status
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["retryable"] is retryable
    assert "CUDA exploded" not in response.json()["error"]["message"]


@pytest.mark.parametrize(
    ("error", "status_code", "code", "retryable"),
    [
        (ValueError("bad input"), 422, "inference_invalid", False),
        (RuntimeError("CUDA exploded"), 503, "inference_failed", True),
        (RuntimeFailureError("vLLM failed"), 503, "inference_failed", True),
    ],
)
def test_runtime_errors_are_classified_in_http_response(
    tmp_path: Path,
    error: Exception,
    status_code: int,
    code: str,
    retryable: bool,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime(transcribe_error=error)
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)

    with TestClient(app) as client:
        response = client.post(
            "/transcribe",
            json=transcribe_payload(
                config, [chunk_entry("chunk-000", audio, 0.0, 1.0)]
            ),
            headers=HEADERS,
        )

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["retryable"] is retryable
    assert "CUDA exploded" not in response.json()["error"]["message"]


def test_worker_closes_runtime_on_shutdown(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime()
    app = create_worker_app(config, runtime=runtime)

    with TestClient(app):
        pass

    assert runtime.close_count == 1


def test_worker_logs_worker_model_request_ids_without_transcript_or_token(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(logging.INFO)
    config = make_config(tmp_path)
    secret_transcript = "SECRET_TRANSCRIPT_SHOULD_NOT_BE_LOGGED"
    runtime = RecordingRuntime(
        results={
            "chunk-000": VllmTranscriptionResult(
                text=f"  {secret_transcript}  ", language="English"
            )
        }
    )
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk-000.wav", 1.0)
    second_audio = write_chunk_wav(tmp_path / "chunk-001.wav", 1.0)

    with TestClient(app) as client:
        response = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [
                    chunk_entry("chunk-000", audio, 0.0, 1.0),
                    chunk_entry("chunk-001", second_audio, 2.0, 3.0),
                ],
                request_id="log-request-123",
            ),
            headers=HEADERS,
        )

    assert response.status_code == 200
    output = capsys.readouterr().out
    assert secret_transcript not in output
    assert TOKEN not in output
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    completed = [
        record for record in records if record.get("event") == "request.completed"
    ]
    assert completed
    transcribe_log = next(
        record for record in completed if record.get("request_id") == "log-request-123"
    )
    assert transcribe_log["component"] == "worker-vllm"
    assert transcribe_log["worker_id"] == "worker-vllm-test"
    assert transcribe_log["model_id"] == "voxtral-mini-3b"
    assert transcribe_log["status_code"] == 200
    assert transcribe_log["path"] == "/transcribe"
    assert transcribe_log["chunk_count"] == 2
    assert all("text" not in record for record in records)
    assert any(
        record.get("event") == "worker.startup.loaded"
        and record.get("component") == "worker-vllm"
        and record.get("worker_id") == "worker-vllm-test"
        and record.get("model_id") == "voxtral-mini-3b"
        and record.get("adapter") == "voxtral-vllm"
        for record in records
    )


def test_worker_logs_request_id_for_auth_and_shape_failures(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(logging.INFO)
    config = make_config(tmp_path)
    app = create_worker_app(config, runtime=RecordingRuntime())

    with TestClient(app) as client:
        unauthorized = client.post(
            "/transcribe",
            json={},
            headers={"X-Request-ID": "auth-failure-123"},
        )
        invalid_shape = client.post(
            "/transcribe",
            json={"request_id": "shape-failure-456", "model": {"id": config.model_id}},
            headers=HEADERS,
        )

    assert unauthorized.status_code == 401
    assert invalid_shape.status_code == 422
    output = capsys.readouterr().out
    assert TOKEN not in output
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    failed = [record for record in records if record.get("event") == "request.failed"]
    assert any(record.get("request_id") == "auth-failure-123" for record in failed)
    assert any(record.get("request_id") == "shape-failure-456" for record in failed)
    assert all(
        record.get("component") == "worker-vllm"
        and record.get("worker_id") == "worker-vllm-test"
        for record in failed
    )
    assert any(
        record.get("error_code") == "invalid_request"
        for record in failed
        if record.get("request_id") == "shape-failure-456"
    )
