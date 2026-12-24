from __future__ import annotations

import threading
import time

import pytest

from asr_worker_vllm.adapters import AdapterChunkResult, VoxtralVllmAdapter
from asr_worker_vllm.audio import ChunkAudio
from asr_worker_vllm.errors import (
    DeterministicInferenceError,
    InvalidLanguageError,
    RuntimeFailureError,
    UnsupportedLanguageError,
    WorkerError,
)
from asr_worker_vllm.parsing import AdapterOptions
from asr_worker_vllm.runtime import (
    HttpVllmClient,
    VllmRuntime,
    VllmTranscriptionResult,
)
from tests.vllm_support import FakeVllmServer, FakeVllmState, VllmCall


def make_chunk(chunk_id: str) -> ChunkAudio:
    return ChunkAudio(
        id=chunk_id,
        start=0.0,
        end=1.0,
        duration=1.0,
        audio_bytes=f"audio-{chunk_id}".encode(),
    )


class FakeAdapterRuntime:
    def __init__(
        self,
        results: dict[str, VllmTranscriptionResult] | None = None,
        *,
        error: Exception | None = None,
        delays: dict[str, float] | None = None,
    ) -> None:
        self.results = results or {}
        self.error = error
        self.delays = delays or {}
        self.calls: list[tuple[str, str | None, AdapterOptions]] = []
        self.active = 0
        self.max_active = 0
        self.lock = threading.Lock()

    def transcribe_chunk(
        self,
        chunk: ChunkAudio,
        *,
        language: str | None,
        options: AdapterOptions,
    ) -> VllmTranscriptionResult:
        with self.lock:
            self.calls.append((chunk.id, language, options))
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            delay = self.delays.get(chunk.id, 0.0)
        try:
            if delay > 0:
                time.sleep(delay)
            if self.error is not None:
                raise self.error
            return self.results.get(
                chunk.id,
                VllmTranscriptionResult(
                    text=f" text {chunk.id} ", language="English"
                ),
            )
        finally:
            with self.lock:
                self.active -= 1

    def is_ready(self) -> bool:
        return True

    def wait_until_ready(self, *, timeout_seconds: float) -> None:
        return None

    def close(self) -> None:
        return None


@pytest.mark.parametrize(
    ("hint", "expected"),
    [
        (None, None),
        ("French", "fr"),
        (" EN ", "en"),
        ("Hindi", "hi"),
    ],
)
def test_adapter_validates_and_normalizes_language_hint(
    hint: str | None, expected: str | None
) -> None:
    assert VoxtralVllmAdapter().validate_language_hint(hint) == expected


def test_adapter_rejects_invalid_and_unsupported_language_hints_before_calls() -> None:
    runtime = FakeAdapterRuntime()
    adapter = VoxtralVllmAdapter()

    with pytest.raises(InvalidLanguageError):
        adapter.validate_language_hint("english!")
    with pytest.raises(UnsupportedLanguageError):
        adapter.validate_language_hint("ru")

    with pytest.raises(InvalidLanguageError):
        adapter.transcribe(
            [make_chunk("chunk-000")],
            runtime=runtime,
            language_hint="english!",
            options=AdapterOptions(),
            default_batch_size=2,
        )
    with pytest.raises(UnsupportedLanguageError):
        adapter.transcribe(
            [make_chunk("chunk-000")],
            runtime=runtime,
            language_hint="ru",
            options=AdapterOptions(),
            default_batch_size=2,
        )
    assert runtime.calls == []


def test_adapter_forwards_options_and_normalizes_text_and_language() -> None:
    runtime = FakeAdapterRuntime(
        {
            "chunk-000": VllmTranscriptionResult(
                text="  cafe\u0301\tmaison <|endoftext|>  ",
                language="French",
            ),
            "chunk-001": VllmTranscriptionResult(
                text="<asr_text>  <|im_start|> ", language="Arabic"
            ),
            "chunk-002": VllmTranscriptionResult(text="plain", language=None),
            "chunk-003": VllmTranscriptionResult(text="raw", language="Russian"),
        }
    )
    options = AdapterOptions(
        batch_size=2,
        temperature=0.25,
        prompt="voice memo",
        max_completion_tokens=128,
    )

    results = VoxtralVllmAdapter().transcribe(
        [
            make_chunk("chunk-000"),
            make_chunk("chunk-001"),
            make_chunk("chunk-002"),
            make_chunk("chunk-003"),
        ],
        runtime=runtime,
        language_hint=" English ",
        options=options,
        default_batch_size=8,
    )

    assert results == [
        AdapterChunkResult(
            id="chunk-000", text="caf\u00e9 maison", language="fr"
        ),
        AdapterChunkResult(id="chunk-001", text="", language="en"),
        AdapterChunkResult(id="chunk-002", text="plain", language="en"),
        AdapterChunkResult(id="chunk-003", text="raw", language="en"),
    ]
    assert all(call[1] == "en" for call in runtime.calls)
    assert all(call[2] is options for call in runtime.calls)


def test_adapter_response_language_preserves_none_when_no_hint_or_supported_result() -> None:
    runtime = FakeAdapterRuntime(
        {
            "chunk-000": VllmTranscriptionResult(text="a", language="Italian"),
            "chunk-001": VllmTranscriptionResult(text="b", language="English"),
            "chunk-002": VllmTranscriptionResult(text="c", language="Russian"),
            "chunk-003": VllmTranscriptionResult(text="d", language="Arabic"),
        }
    )

    results = VoxtralVllmAdapter().transcribe(
        [
            make_chunk("chunk-000"),
            make_chunk("chunk-001"),
            make_chunk("chunk-002"),
            make_chunk("chunk-003"),
        ],
        runtime=runtime,
        language_hint=None,
        options=AdapterOptions(),
        default_batch_size=1,
    )

    assert [result.language for result in results] == ["it", "en", None, None]


def test_adapter_empty_chunk_list_returns_empty_without_calling_runtime() -> None:
    runtime = FakeAdapterRuntime()

    results = VoxtralVllmAdapter().transcribe(
        [],
        runtime=runtime,
        language_hint=None,
        options=AdapterOptions(),
        default_batch_size=8,
    )

    assert results == []
    assert runtime.calls == []


def test_adapter_bounds_concurrency_to_default_batch_size_and_preserves_order() -> None:
    runtime = FakeAdapterRuntime(
        delays={
            "chunk-000": 0.15,
            "chunk-001": 0.01,
            "chunk-002": 0.01,
            "chunk-003": 0.01,
        }
    )
    chunks = [make_chunk(f"chunk-{index:03d}") for index in range(4)]

    results = VoxtralVllmAdapter().transcribe(
        chunks,
        runtime=runtime,
        language_hint=None,
        options=AdapterOptions(),
        default_batch_size=2,
    )

    assert [result.id for result in results] == [chunk.id for chunk in chunks]
    assert runtime.max_active == 2


def test_adapter_options_batch_size_overrides_default_concurrency_cap() -> None:
    runtime = FakeAdapterRuntime(
        delays={f"chunk-{index:03d}": 0.03 for index in range(6)}
    )
    chunks = [make_chunk(f"chunk-{index:03d}") for index in range(6)]

    results = VoxtralVllmAdapter().transcribe(
        chunks,
        runtime=runtime,
        language_hint=None,
        options=AdapterOptions(batch_size=3),
        default_batch_size=1,
    )

    assert [result.id for result in results] == [chunk.id for chunk in chunks]
    assert runtime.max_active <= 3
    assert runtime.max_active >= 2


def test_adapter_rejects_invalid_default_batch_size() -> None:
    runtime = FakeAdapterRuntime()
    adapter = VoxtralVllmAdapter()

    with pytest.raises(ValueError, match="default_batch_size"):
        adapter.transcribe(
            [make_chunk("chunk-000")],
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=0,
        )
    with pytest.raises(ValueError, match="default_batch_size"):
        adapter.transcribe(
            [make_chunk("chunk-000")],
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=129,
        )


def test_adapter_uses_real_loopback_http_runtime_with_bounded_concurrency() -> None:
    def handler(call: VllmCall) -> tuple[int, dict[str, object]]:
        return (
            200,
            {
                "text": f"  <|im_start|> {call.filename}  <asr_text> ",
                "language": "French",
            },
        )

    state = FakeVllmState(
        handler=handler,
        delays_by_filename={
            "chunk-000.wav": 0.15,
            "chunk-001.wav": 0.01,
            "chunk-002.wav": 0.01,
            "chunk-003.wav": 0.01,
        },
    )
    with FakeVllmServer(state) as server:
        client = HttpVllmClient(
            base_url=server.url,
            model_name="voxtral-mini-3b",
            timeout=5.0,
        )
        runtime = VllmRuntime(client)
        try:
            results = VoxtralVllmAdapter().transcribe(
                [make_chunk(f"chunk-{index:03d}") for index in range(4)],
                runtime=runtime,
                language_hint="French",
                options=AdapterOptions(
                    batch_size=2,
                    temperature=0.2,
                    prompt="voice",
                    max_completion_tokens=64,
                ),
                default_batch_size=8,
            )
        finally:
            runtime.close()
        server.wait_for_calls(4)

    assert [result.id for result in results] == [
        "chunk-000",
        "chunk-001",
        "chunk-002",
        "chunk-003",
    ]
    assert [result.text for result in results] == [
        "chunk-000.wav",
        "chunk-001.wav",
        "chunk-002.wav",
        "chunk-003.wav",
    ]
    assert [result.language for result in results] == ["fr", "fr", "fr", "fr"]
    assert state.max_active == 2
    assert len(state.calls) == 4
    assert all(call.language == "fr" for call in state.calls)
    assert all(call.temperature == "0.2" for call in state.calls)
    assert all(call.prompt == "voice" for call in state.calls)
    assert all(call.max_completion_tokens == "64" for call in state.calls)
    assert {call.filename for call in state.calls} == {
        "chunk-000.wav",
        "chunk-001.wav",
        "chunk-002.wav",
        "chunk-003.wav",
    }


@pytest.mark.parametrize(
    ("error", "error_type", "status_code", "code", "retryable"),
    [
        (
            ValueError("bad input"),
            DeterministicInferenceError,
            422,
            "inference_invalid",
            False,
        ),
        (
            RuntimeError("CUDA exploded"),
            RuntimeFailureError,
            503,
            "inference_failed",
            True,
        ),
        (
            MemoryError("oom"),
            RuntimeFailureError,
            503,
            "out_of_memory",
            True,
        ),
    ],
)
def test_adapter_classifies_runtime_failures(
    error: Exception,
    error_type: type[WorkerError],
    status_code: int,
    code: str,
    retryable: bool,
) -> None:
    runtime = FakeAdapterRuntime(error=error)

    with pytest.raises(error_type) as excinfo:
        VoxtralVllmAdapter().transcribe(
            [make_chunk("chunk-000")],
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=2,
        )

    assert excinfo.value.status_code == status_code
    assert excinfo.value.code == code
    assert excinfo.value.retryable is retryable
    assert "CUDA exploded" not in str(excinfo.value)


def test_adapter_passes_through_already_classified_worker_error() -> None:
    existing = DeterministicInferenceError("rejected by vllm")
    runtime = FakeAdapterRuntime(error=existing)

    with pytest.raises(DeterministicInferenceError) as excinfo:
        VoxtralVllmAdapter().transcribe(
            [make_chunk("chunk-000")],
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=2,
        )

    assert excinfo.value is existing
