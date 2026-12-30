from __future__ import annotations

import array
import json
import logging
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from asr_worker_qwen_hf.app import create_worker_app
from asr_worker_qwen_hf.config import WorkerConfig
from asr_worker_qwen_hf.errors import SnapshotValidationError, WorkerStartupError
from asr_worker_qwen_hf.logging_setup import configure_logging
from asr_worker_qwen_hf.runtime import GenerationItem
from asr_worker_qwen_hf.snapshot import SnapshotInfo
from tests.qwen_hf_support import write_qwen_snapshot

TOKEN = "test-internal-token"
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
    load_calls: list[tuple[SnapshotInfo, int, float]] = field(default_factory=list)
    calls: list[RuntimeCall] = field(default_factory=list)

    def load(
        self,
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
    ) -> None:
        if self.load_error is not None:
            raise self.load_error
        self.load_calls.append((snapshot, gpu_id, gpu_memory_utilization))

    def generate_batch(
        self,
        items: list[GenerationItem] | tuple[GenerationItem, ...],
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


def write_chunk_wav(
    path: Path,
    seconds: float,
    *,
    sample_rate: int = 16_000,
    channels: int = 1,
) -> Path:
    frame_count = round(seconds * sample_rate)
    samples = array.array("h", [1000] * (frame_count * channels))
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(channels)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(samples.tobytes())
    return path


def make_config(
    tmp_path: Path,
    *,
    adapter: str = "fihria",
    model_id: str = "fihria-asr-0.6b",
    batch_size: int = 8,
) -> WorkerConfig:
    snapshot = write_qwen_snapshot(
        tmp_path / "snapshot",
        adapter=adapter,
    )
    return WorkerConfig(
        model_id=model_id,
        model_path=snapshot,
        adapter=adapter,
        internal_token=TOKEN,
        gpu_id=1,
        gpu_memory_utilization=0.25,
        batch_size=batch_size,
        worker_id="worker-test",
    )


def transcribe_payload(
    config: WorkerConfig,
    chunks: list[dict[str, Any]],
    *,
    request_id: str = "worker-test-request",
    model_id: str | None = None,
    language: str | None = None,
    adapter_options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "request_id": request_id,
        "model": {
            "id": model_id or config.model_id,
            "path": str(config.model_path),
        },
        "chunks": chunks,
        "options": {
            "language": language,
            "adapter_options": adapter_options or {},
        },
    }


def test_startup_validates_snapshot_and_loads_bf16_on_assigned_gpu(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime()

    app = create_worker_app(config, runtime=runtime)

    assert len(runtime.load_calls) == 1
    snapshot, gpu_id, fraction = runtime.load_calls[0]
    assert snapshot.adapter == "fihria"
    assert snapshot.eos_token_id == 2
    assert snapshot.path == config.model_path.resolve()
    assert gpu_id == 1
    assert fraction == 0.25
    assert app.state.worker_config.model_id == config.model_id


def test_startup_fails_clearly_for_invalid_snapshot_before_loading(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    (config.model_path / "merges.txt").unlink()
    runtime = RecordingRuntime()

    with pytest.raises(SnapshotValidationError, match="merges.txt") as excinfo:
        create_worker_app(config, runtime=runtime)

    assert excinfo.value.code == "invalid_snapshot"
    assert excinfo.value.retryable is False
    assert runtime.load_calls == []


def test_startup_runtime_failure_is_retryable_and_clear(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime(load_error=RuntimeError("CUDA is not available"))

    with pytest.raises(WorkerStartupError, match="CUDA is not available") as excinfo:
        create_worker_app(config, runtime=runtime)

    assert excinfo.value.code == "startup_failed"
    assert excinfo.value.retryable is True


def test_health_and_capabilities_require_internal_token(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    app = create_worker_app(config, runtime=RecordingRuntime())

    with TestClient(app) as client:
        for path in ("/health", "/capabilities"):
            missing = client.get(path)
            assert missing.status_code == 401
            assert missing.json()["error"]["code"] == "unauthorized"
            assert missing.json()["error"]["retryable"] is False

        health = client.get("/health", headers=HEADERS)
        capabilities = client.get("/capabilities", headers=HEADERS)

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": "0.1.0"}
    assert capabilities.status_code == 200
    assert capabilities.json() == {
        "worker": "qwen-hf",
        "version": "0.1.0",
        "adapters": ["fihria"],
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


def test_transcribe_returns_ordered_parsed_chunk_results(tmp_path: Path) -> None:
    config = make_config(tmp_path, batch_size=1)
    runtime = RecordingRuntime(
        outputs=[
            "language Darija<asr_text>التلفون ديالي طاح",
            "language Arabicمرحبا <|im_end|>",
        ]
    )
    app = create_worker_app(config, runtime=runtime)
    first_audio = write_chunk_wav(tmp_path / "chunk-000.wav", 0.5)
    second_audio = write_chunk_wav(tmp_path / "chunk-001.wav", 3.0)
    payload = transcribe_payload(
        config,
        [
            {
                "id": "chunk-000",
                "path": str(first_audio),
                "start": 0.0,
                "end": 0.5,
            },
            {
                "id": "chunk-001",
                "path": str(second_audio),
                "start": 2.0,
                "end": 5.0,
            },
        ],
        language="ary",
    )

    with TestClient(app) as client:
        response = client.post("/transcribe", json=payload, headers=HEADERS)

    assert response.status_code == 200, response.text
    assert response.json() == {
        "request_id": "worker-test-request",
        "model_id": "fihria-asr-0.6b",
        "language": "ary",
        "chunks": [
            {"id": "chunk-000", "text": "التلفون ديالي طاح", "language": "ary"},
            {"id": "chunk-001", "text": "مرحبا", "language": "ar"},
        ],
    }
    assert [call.item_lengths for call in runtime.calls] == [[8000], [48000]]
    assert [call.max_new_tokens for call in runtime.calls] == [[32], [46]]
    assert [call.language for call in runtime.calls] == [None, None]


def test_transcribe_passes_language_hint_and_adapter_options(tmp_path: Path) -> None:
    config = make_config(tmp_path, batch_size=8)
    runtime = RecordingRuntime(
        outputs=[
            "language Arabic<asr_text>واحد",
            "language Arabic<asr_text>اثنين",
        ]
    )
    app = create_worker_app(config, runtime=runtime)
    first = write_chunk_wav(tmp_path / "a.wav", 1.0)
    second = write_chunk_wav(tmp_path / "b.wav", 2.0)
    payload = transcribe_payload(
        config,
        [
            {"id": "chunk-000", "path": str(first), "start": 0.0, "end": 1.0},
            {"id": "chunk-001", "path": str(second), "start": 1.0, "end": 3.0},
        ],
        language="ar",
        adapter_options={"batch_size": 4, "max_new_tokens": 77},
    )

    with TestClient(app) as client:
        response = client.post("/transcribe", json=payload, headers=HEADERS)

    assert response.status_code == 200, response.text
    assert [call.language for call in runtime.calls] == ["Arabic"]
    assert runtime.calls[0].max_new_tokens == [77, 77]


def test_moulsot_capabilities_and_arabic_default_through_http(tmp_path: Path) -> None:
    config = make_config(
        tmp_path,
        adapter="moulsot",
        model_id="moulsot-0.3",
    )
    runtime = RecordingRuntime(outputs=["كلام   واضح <|endoftext|>"])
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    payload = transcribe_payload(
        config,
        [{"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0}],
    )

    with TestClient(app) as client:
        capabilities = client.get("/capabilities", headers=HEADERS)
        response = client.post("/transcribe", json=payload, headers=HEADERS)

    assert capabilities.json()["adapters"] == ["moulsot"]
    assert response.status_code == 200, response.text
    assert runtime.calls[0].language == "Arabic"
    assert response.json()["chunks"] == [
        {"id": "chunk-000", "text": "كلام واضح", "language": "ar"}
    ]
    assert response.json()["language"] == "ar"


def test_transcribe_rejects_model_mismatch_and_invalid_language(
    tmp_path: Path,
) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime(outputs=["unused"])
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    chunk = {"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0}

    with TestClient(app) as client:
        mismatch = client.post(
            "/transcribe",
            json=transcribe_payload(config, [chunk], model_id="other-model"),
            headers=HEADERS,
        )
        bad_language = client.post(
            "/transcribe",
            json=transcribe_payload(config, [chunk], language="english!"),
            headers=HEADERS,
        )
        unsupported = client.post(
            "/transcribe",
            json=transcribe_payload(config, [chunk], language="xx"),
            headers=HEADERS,
        )
        bad_options = client.post(
            "/transcribe",
            json=transcribe_payload(config, [chunk], adapter_options={"nope": 1}),
            headers=HEADERS,
        )

    assert mismatch.status_code == 422
    assert mismatch.json()["error"]["code"] == "model_mismatch"
    assert mismatch.json()["error"]["retryable"] is False
    assert bad_language.status_code == 422
    assert bad_language.json()["error"]["code"] == "invalid_language"
    assert unsupported.status_code == 422
    assert unsupported.json()["error"]["code"] == "unsupported_language"
    assert bad_options.status_code == 422
    assert bad_options.json()["error"]["code"] == "invalid_adapter_options"
    assert runtime.calls == []


def test_transcribe_validates_chunk_ordering_and_wav_shape(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    runtime = RecordingRuntime(outputs=["unused"])
    app = create_worker_app(config, runtime=runtime)
    audio = write_chunk_wav(tmp_path / "chunk.wav", 1.0)
    stereo_44k = write_chunk_wav(
        tmp_path / "stereo.wav", 1.0, sample_rate=44_100, channels=2
    )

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
        invalid_options = client.post(
            "/transcribe",
            json=transcribe_payload(
                config,
                [{"id": "chunk-000", "path": str(audio), "start": 0.0, "end": 1.0}],
                adapter_options={"batch_size": 0},
            ),
            headers=HEADERS,
        )

    for response in (duplicate, unordered, wrong_format, missing_file):
        assert response.status_code == 422
        assert response.json()["error"]["retryable"] is False
    assert duplicate.json()["error"]["code"] == "invalid_request"
    assert unordered.json()["error"]["code"] == "invalid_request"
    assert wrong_format.json()["error"]["code"] == "invalid_audio"
    assert "16 kHz" in wrong_format.json()["error"]["message"]
    assert missing_file.json()["error"]["code"] == "invalid_audio"
    assert invalid_options.json()["error"]["code"] == "invalid_adapter_options"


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
    assert not_found.json()["error"]["retryable"] is False


@pytest.mark.parametrize(
    ("error", "status_code", "code", "retryable"),
    [
        (ValueError("bad input"), 422, "inference_invalid", False),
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
    assert response.json()["error"]["retryable"] is retryable
    assert "CUDA exploded" not in response.json()["error"]["message"]


def test_worker_logs_worker_model_request_ids_without_transcript_or_token(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging(logging.INFO)
    config = make_config(tmp_path)
    secret_transcript = "SECRET_TRANSCRIPT_SHOULD_NOT_BE_LOGGED"
    runtime = RecordingRuntime(
        outputs=[f"language Darija<asr_text>{secret_transcript}"]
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
    assert transcribe_log["worker_id"] == "worker-test"
    assert transcribe_log["model_id"] == "fihria-asr-0.6b"
    assert transcribe_log["status_code"] == 200
    assert transcribe_log["path"] == "/transcribe"
    assert all("text" not in record for record in records)
    assert any(
        record.get("event") == "worker.startup.loaded"
        and record.get("worker_id") == "worker-test"
        and record.get("model_id") == "fihria-asr-0.6b"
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
    assert all(record.get("worker_id") == "worker-test" for record in failed)
