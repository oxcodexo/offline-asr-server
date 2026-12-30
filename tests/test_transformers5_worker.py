from __future__ import annotations

import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from asr_worker_transformers5.app import create_worker_app
from asr_worker_transformers5.config import WorkerConfig
from asr_worker_transformers5.errors import (
    SnapshotValidationError,
    WorkerStartupError,
)
from asr_worker_transformers5.logging_setup import configure_logging
from asr_worker_transformers5.parsing import ManifestAdapterOptions
from asr_worker_transformers5.runtime import GenerationItem
from asr_worker_transformers5.snapshot import SnapshotInfo
from tests.transformers5_support import (
    write_chunk_wav,
    write_generic_snapshot,
    write_voxtral_snapshot,
)

TOKEN = "transformers5-test-internal-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}


@dataclass
class RuntimeCall:
    item_lengths: list[int]
    max_new_tokens: list[int]
    language: str | None


@dataclass
class RecordingRuntime:
    outputs: list[str] = field(default_factory=list)
    load_error: Exception | None = None
    generate_error: Exception | None = None
    load_calls: list[tuple[SnapshotInfo, int, float, ManifestAdapterOptions | None]] = (
        field(default_factory=list)
    )
    calls: list[RuntimeCall] = field(default_factory=list)

    def load(
        self,
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
        options: ManifestAdapterOptions | None = None,
    ) -> None:
        if self.load_error is not None:
            raise self.load_error
        self.load_calls.append((snapshot, gpu_id, gpu_memory_utilization, options))

    def generate_batch(
        self,
        items: Sequence[GenerationItem],
        *,
        language: str | None,
    ) -> list[str]:
        self.calls.append(
            RuntimeCall(
                item_lengths=[int(item.audio.shape[0]) for item in items],
                max_new_tokens=[item.max_new_tokens for item in items],
                language=language,
            )
        )
        if self.generate_error is not None:
            raise self.generate_error
        if len(self.outputs) < len(items):
            raise AssertionError("recording runtime has no outputs left")
        result = self.outputs[: len(items)]
        self.outputs = self.outputs[len(items) :]
        return result


def make_config(
    tmp_path: Path,
    *,
    adapter: str = "voxtral-realtime",
    model_id: str = "voxtral-realtime-4b",
    adapter_options: ManifestAdapterOptions | None = None,
    batch_size: int = 8,
    chunk_max_seconds: float = 30.0,
) -> WorkerConfig:
    if adapter == "voxtral-realtime":
        snapshot = write_voxtral_snapshot(tmp_path / "snapshot", variant="realtime")
    else:
        snapshot = write_generic_snapshot(
            tmp_path / "snapshot",
            architecture="WhisperForConditionalGeneration",
        )
    return WorkerConfig(
        model_id=model_id,
        model_path=snapshot,
        adapter=adapter,
        internal_token=TOKEN,
        gpu_id=1,
        gpu_memory_utilization=0.25,
        batch_size=batch_size,
        chunk_max_seconds=chunk_max_seconds,
        adapter_options=adapter_options or ManifestAdapterOptions(),
        worker_id="worker-test",
    )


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


def test_startup_validates_snapshot_and_loads_on_assigned_gpu_with_options(
    tmp_path: Path,
) -> None:
    manifest_options = ManifestAdapterOptions(batch_size=4, max_new_tokens=128)
    config = make_config(
        tmp_path,
        adapter_options=manifest_options,
    )
    runtime = RecordingRuntime()

    app = create_worker_app(config, runtime=runtime)

    assert len(runtime.load_calls) == 1
    snapshot, gpu_id, fraction, options = runtime.load_calls[0]
    assert snapshot.adapter == "voxtral-realtime"
    assert snapshot.dtype == "bfloat16"
    assert snapshot.eos_token_id == 2
    assert snapshot.path == config.model_path.resolve()
    assert gpu_id == 1
    assert fraction == 0.25
    assert options == manifest_options
    assert app.state.worker_config.model_id == config.model_id
    assert app.state.snapshot == snapshot


def test_startup_fails_clearly_for_invalid_snapshot_before_loading(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    (config.model_path / "tekken.json").unlink()
    runtime = RecordingRuntime()

    with pytest.raises(SnapshotValidationError, match="tekken.json") as excinfo:
        create_worker_app(config, runtime=runtime)

    assert excinfo.value.code == "invalid_snapshot"
    assert excinfo.value.retryable is False
    assert runtime.load_calls == []


def test_startup_runtime_failure_is_retryable_and_clear(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(logging.INFO)
    config = make_config(tmp_path)
    runtime = RecordingRuntime(load_error=RuntimeError("CUDA is not available"))

    with pytest.raises(
        WorkerStartupError, match="failed to load the model snapshot"
    ) as excinfo:
        create_worker_app(config, runtime=runtime)

    assert excinfo.value.code == "startup_failed"
    assert excinfo.value.status_code == 503
    assert excinfo.value.retryable is True
    assert "CUDA is not available" not in str(excinfo.value)
    output = capsys.readouterr().out
    assert "CUDA is not available" not in output
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    failed = [
        record for record in records if record.get("event") == "worker.startup.failed"
    ]
    assert failed
    startup_log = failed[-1]
    assert startup_log["error_code"] == "startup_failed"
    assert startup_log["error_type"] == "worker_error"
    assert startup_log["error"] == (
        "The worker failed to load the model snapshot during startup."
    )
    assert startup_log["reason"] == "RuntimeError"


def test_health_and_capabilities_require_internal_token(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    app = create_worker_app(config, runtime=RecordingRuntime())

    with TestClient(app) as client:
        for path in ("/health", "/capabilities"):
            missing = client.get(path)
            assert missing.status_code == 401
            assert missing.json()["error"]["code"] == "unauthorized"
            assert missing.json()["error"]["type"] == "worker_error"
            assert missing.json()["error"]["retryable"] is False

        health = client.get("/health", headers=HEADERS)
        capabilities = client.get("/capabilities", headers=HEADERS)

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": "0.1.0"}
    assert capabilities.status_code == 200
    assert capabilities.json() == {
        "worker": "transformers5",
        "version": "0.1.0",
        "adapters": ["voxtral-realtime"],
        "supports_segments": True,
        "supports_language": True,
        "capabilities": {
            "segments": True,
            "word_timestamps": False,
            "diarization": False,
            "translation": False,
            "speech_translation_targets": [],
            "language_detection": False,
            "prompt_support": False,
            "streaming": False,
            "alignment": False,
            "refinement": False,
            "vocal_isolation": False,
            "dictation_readiness": False,
        },
        "languages": [],
    }


def test_transcribe_returns_ordered_normalized_results_and_honors_options(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path, batch_size=8)
    runtime = RecordingRuntime(
        outputs=[
            "  <|im_start|> lang:ar  الأول   ",
            "second <asr_text>",
            "third",
        ]
    )
    app = create_worker_app(config, runtime=runtime)
    first = write_chunk_wav(tmp_path / "a.wav", 0.5)
    second = write_chunk_wav(tmp_path / "b.wav", 3.0)
    third = write_chunk_wav(tmp_path / "c.wav", 1.0)
    payload = transcribe_payload(
        config,
        [
            {"id": "chunk-000", "path": str(first), "start": 0.0, "end": 0.5},
            {"id": "chunk-001", "path": str(second), "start": 1.0, "end": 4.0},
            {"id": "chunk-002", "path": str(third), "start": 5.0, "end": 6.0},
        ],
        language="Arabic",
        adapter_options={"batch_size": 2, "max_new_tokens": 77},
    )

    with TestClient(app) as client:
        response = client.post("/transcribe", json=payload, headers=HEADERS)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "request_id": "worker-test-request",
        "model_id": "voxtral-realtime-4b",
        "language": "ar",
        "chunks": [
            {"id": "chunk-000", "text": "الأول", "language": "ar"},
            {"id": "chunk-001", "text": "second", "language": "ar"},
            {"id": "chunk-002", "text": "third", "language": "ar"},
        ],
    }
    assert [call.item_lengths for call in runtime.calls] == [
        [8000, 48000],
        [16000],
    ]
    assert [call.max_new_tokens for call in runtime.calls] == [
        [77, 77],
        [77],
    ]
    assert [call.language for call in runtime.calls] == [None, None]
    assert response.headers["X-Request-ID"] == "worker-test-request"


def test_transcribe_passes_validated_language_hint_metadata_without_prompt(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime(outputs=["نص"])
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    payload = transcribe_payload(
        config,
        [{"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0}],
        language="Darija",
    )

    with TestClient(app) as client:
        response = client.post("/transcribe", json=payload, headers=HEADERS)

    assert response.status_code == 200, response.text
    assert response.json()["language"] == "ary"
    assert response.json()["chunks"][0]["language"] == "ary"
    assert runtime.calls[0].language is None


def test_generic_worker_uses_manifest_options_and_supported_languages(
    tmp_path: Path,
) -> None:
    options = ManifestAdapterOptions(
        dtype="float16",
        model_task="seq2seq",
        model_attn_implementation="sdpa",
        processor_padding=False,
        language_mode="prompt",
        default_language="ar",
        supported_languages=("ar", "en"),
    )
    config = make_config(
        tmp_path,
        adapter="hf-generic",
        model_id="whisper-small",
        adapter_options=options,
    )
    runtime = RecordingRuntime(outputs=["مرحبا", "hello"])
    app = create_worker_app(config, runtime=runtime)
    first = write_chunk_wav(tmp_path / "a.wav", 1.0)
    second = write_chunk_wav(tmp_path / "b.wav", 1.0)
    payload = transcribe_payload(
        config,
        [
            {"id": "chunk-000", "path": str(first), "start": 0.0, "end": 1.0},
            {"id": "chunk-001", "path": str(second), "start": 1.0, "end": 2.0},
        ],
    )

    with TestClient(app) as client:
        response = client.post("/transcribe", json=payload, headers=HEADERS)

    assert response.status_code == 200, response.text
    assert runtime.load_calls[0][3] == options
    assert runtime.load_calls[0][0].adapter == "hf-generic"
    assert runtime.load_calls[0][0].dtype == "float16"
    assert runtime.calls[0].language == "ar"
    assert response.json()["language"] == "ar"
    assert [chunk["language"] for chunk in response.json()["chunks"]] == ["ar", "ar"]

    with TestClient(app) as client:
        unsupported = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [{"id": "chunk-000", "path": str(first), "start": 0.0, "end": 1.0}],
                language="fr",
            ),
            headers=HEADERS,
        )

    assert unsupported.status_code == 422
    assert unsupported.json()["error"]["code"] == "unsupported_language"
    assert unsupported.json()["error"]["retryable"] is False


def test_transcribe_rejects_chunks_over_configured_cap(tmp_path: Path) -> None:
    config = make_config(tmp_path, chunk_max_seconds=2.0)
    runtime = RecordingRuntime(outputs=["unused"])
    app = create_worker_app(config, runtime=runtime)
    too_long = write_chunk_wav(tmp_path / "long.wav", 2.5)
    allowed = write_chunk_wav(tmp_path / "allowed.wav", 2.0)

    with TestClient(app) as client:
        rejected = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [{"id": "chunk-000", "path": str(too_long), "start": 0.0, "end": 2.5}],
            ),
            headers=HEADERS,
        )
        accepted = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [{"id": "chunk-000", "path": str(allowed), "start": 0.0, "end": 2.0}],
            ),
            headers=HEADERS,
        )

    assert rejected.status_code == 422
    assert rejected.json()["error"]["code"] == "invalid_request"
    assert rejected.json()["error"]["retryable"] is False
    assert "chunk cap" in rejected.json()["error"]["message"]
    assert accepted.status_code == 200, accepted.text
    assert len(runtime.calls) == 1


def test_transcribe_rejects_model_mismatch_and_invalid_options(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime(outputs=["unused"])
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    chunk = {"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0}

    with TestClient(app) as client:
        mismatch_id = client.post(
            "/transcribe",
            json=transcribe_payload(config, [chunk], model_id="other-model"),
            headers=HEADERS,
        )
        mismatch_path = client.post(
            "/transcribe",
            json=transcribe_payload(config, [chunk], model_path="/models/other"),
            headers=HEADERS,
        )
        bad_language = client.post(
            "/transcribe",
            json=transcribe_payload(config, [chunk], language="english!"),
            headers=HEADERS,
        )
        bad_options = client.post(
            "/transcribe",
            json=transcribe_payload(config, [chunk], adapter_options={"nope": 1}),
            headers=HEADERS,
        )

    for response in (mismatch_id, mismatch_path):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "model_mismatch"
        assert response.json()["error"]["retryable"] is False
    assert bad_language.status_code == 422
    assert bad_language.json()["error"]["code"] == "invalid_language"
    assert bad_options.status_code == 422
    assert bad_options.json()["error"]["code"] == "invalid_adapter_options"
    assert runtime.calls == []


def test_transcribe_validates_chunk_ordering_ids_and_wav_shape(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime(outputs=["unused"])
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    stereo_44k = write_chunk_wav(
        tmp_path / "stereo.wav", 1.0, sample_rate=44_100, channels=2
    )
    wrong_duration = write_chunk_wav(tmp_path / "short.wav", 0.2)

    with TestClient(app) as client:
        duplicate = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [
                    {"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0},
                    {"id": "chunk-000", "path": str(audio), "start": 1.0, "end": 2.0},
                ],
            ),
            headers=HEADERS,
        )
        unordered = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [
                    {"id": "chunk-001", "path": str(audio), "start": 2.0, "end": 3.0},
                    {"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0},
                ],
            ),
            headers=HEADERS,
        )
        overlapping = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [
                    {"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0},
                    {"id": "chunk-001", "path": str(audio), "start": 0.5, "end": 1.0},
                ],
            ),
            headers=HEADERS,
        )
        reversed_span = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [{"id": "chunk-000", "path": str(audio), "start": 1.0, "end": 1.0}],
            ),
            headers=HEADERS,
        )
        wrong_format = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [
                    {
                        "id": "chunk-000",
                        "path": str(stereo_44k),
                        "start": 0.0,
                        "end": 1.0,
                    }
                ],
            ),
            headers=HEADERS,
        )
        missing_file = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [
                    {
                        "id": "chunk-000",
                        "path": str(tmp_path / "missing.wav"),
                        "start": 0.0,
                        "end": 1.0,
                    }
                ],
            ),
            headers=HEADERS,
        )
        duration_mismatch = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [
                    {
                        "id": "chunk-000",
                        "path": str(wrong_duration),
                        "start": 0.0,
                        "end": 1.0,
                    }
                ],
            ),
            headers=HEADERS,
        )

    assert duplicate.status_code == 422
    assert duplicate.json()["error"]["code"] == "invalid_request"
    assert unordered.status_code == 422
    assert unordered.json()["error"]["code"] == "invalid_request"
    assert overlapping.status_code == 422
    assert overlapping.json()["error"]["code"] == "invalid_request"
    assert reversed_span.status_code == 422
    assert reversed_span.json()["error"]["code"] == "invalid_request"
    for response in (wrong_format, missing_file, duration_mismatch):
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "invalid_audio"
        assert response.json()["error"]["retryable"] is False
    assert "16 kHz" in wrong_format.json()["error"]["message"]
    assert "duration" in duration_mismatch.json()["error"]["message"]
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
    assert invalid.json()["error"]["type"] == "worker_error"
    assert invalid.json()["error"]["retryable"] is False
    assert not_found.status_code == 404
    assert not_found.json()["error"]["type"] == "worker_error"
    assert not_found.json()["error"]["retryable"] is False


@pytest.mark.parametrize(
    ("error", "status_code", "code", "retryable"),
    [
        (ValueError("bad input"), 422, "inference_invalid", False),
        (TypeError("bad type"), 422, "inference_invalid", False),
        (RuntimeError("CUDA exploded"), 503, "inference_failed", True),
        (MemoryError("oom"), 503, "out_of_memory", True),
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
    runtime = RecordingRuntime(generate_error=error)
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)

    with TestClient(app) as client:
        response = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [{"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0}],
            ),
            headers=HEADERS,
        )

    assert response.status_code == status_code
    assert response.json()["error"]["code"] == code
    assert response.json()["error"]["type"] == "worker_error"
    assert response.json()["error"]["retryable"] is retryable
    assert "CUDA exploded" not in response.json()["error"]["message"]
    assert "bad input" not in response.json()["error"]["message"]


def test_worker_logs_worker_model_request_ids_without_transcript_or_token(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(logging.INFO)
    config = make_config(tmp_path)
    secret_transcript = "SECRET_TRANSCRIPT_SHOULD_NOT_BE_LOGGED"
    runtime = RecordingRuntime(
        outputs=[f"language Arabic<asr_text>{secret_transcript}"]
    )
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)

    with TestClient(app) as client:
        response = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [{"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0}],
                request_id="log-request-123",
            ),
            headers={**HEADERS, "X-Request-ID": "header-request-456"},
        )

    assert response.status_code == 200, response.text
    assert response.headers["X-Request-ID"] == "log-request-123"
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
    assert transcribe_log["component"] == "worker-transformers5"
    assert transcribe_log["worker_id"] == "worker-test"
    assert transcribe_log["model_id"] == "voxtral-realtime-4b"
    assert transcribe_log["status_code"] == 200
    assert transcribe_log["path"] == "/transcribe"
    assert transcribe_log["chunk_count"] == 1
    assert all("text" not in record for record in records)
    assert any(
        record.get("event") == "worker.startup.loaded"
        and record.get("worker_id") == "worker-test"
        and record.get("model_id") == "voxtral-realtime-4b"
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
        record.get("worker_id") == "worker-test"
        and record.get("model_id") == "voxtral-realtime-4b"
        and record.get("component") == "worker-transformers5"
        for record in failed
    )
    assert all(
        record.get("error_code") is not None
        and record.get("error_type") == "worker_error"
        for record in failed
    )
    by_request = {record.get("request_id"): record for record in failed}
    assert by_request["auth-failure-123"]["error_code"] == "unauthorized"
    assert by_request["shape-failure-456"]["error_code"] == "invalid_request"


def test_unexpected_exception_returns_classified_503_and_logs_error_fields(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    configure_logging(logging.INFO)
    config = make_config(tmp_path)
    app = create_worker_app(config, runtime=RecordingRuntime())

    @app.get("/explode")
    async def explode() -> dict[str, str]:
        raise RuntimeError("SECRET_RUNTIME_DETAIL")

    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.get(
            "/explode", headers={"X-Request-ID": "exception-request-789"}
        )

    assert response.status_code == 503
    assert response.json() == {
        "error": {
            "message": "The worker runtime failed unexpectedly.",
            "type": "worker_error",
            "code": "inference_failed",
            "retryable": True,
        }
    }
    output = capsys.readouterr().out
    assert "SECRET_RUNTIME_DETAIL" not in output
    records = [json.loads(line) for line in output.splitlines() if line.startswith("{")]
    failed = [
        record
        for record in records
        if record.get("event") == "request.failed"
        and record.get("request_id") == "exception-request-789"
    ]
    assert failed
    request_log = failed[-1]
    assert request_log["status_code"] == 503
    assert request_log["error_code"] == "inference_failed"
    assert request_log["error_type"] == "worker_error"
    assert request_log["component"] == "worker-transformers5"
    assert request_log["worker_id"] == "worker-test"
    assert request_log["model_id"] == "voxtral-realtime-4b"
