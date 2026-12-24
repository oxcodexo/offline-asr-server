from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from asr_worker_transformers5.adapters import (
    AdapterChunkResult,
    DecodedChunk,
    HfGenericAdapter,
    VoxtralRealtimeAdapter,
    create_adapter,
)
from asr_worker_transformers5.errors import (
    DeterministicInferenceError,
    InvalidLanguageError,
    RuntimeFailureError,
    UnsupportedLanguageError,
)
from asr_worker_transformers5.parsing import (
    AdapterOptions,
    ManifestAdapterOptions,
    parse_manifest_adapter_options,
)
from asr_worker_transformers5.runtime import GenerationItem
from asr_worker_transformers5.snapshot import SnapshotInfo, validate_snapshot
from tests.transformers5_support import (
    write_generic_snapshot,
    write_voxtral_snapshot,
)


@dataclass
class RuntimeCall:
    item_count: int
    max_new_tokens: list[int]
    audio_lengths: list[int]
    language: str | None


class FakeAdapterRuntime:
    def __init__(
        self,
        outputs: list[str] | None = None,
        *,
        error: Exception | None = None,
    ) -> None:
        self.outputs = list(outputs or [])
        self.error = error
        self.calls: list[RuntimeCall] = []

    def load(
        self,
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
        options: ManifestAdapterOptions | None = None,
    ) -> None:
        raise AssertionError("adapter tests use a preloaded runtime")

    def generate_batch(
        self,
        items: Sequence[GenerationItem],
        *,
        language: str | None,
    ) -> list[str]:
        self.calls.append(
            RuntimeCall(
                item_count=len(items),
                max_new_tokens=[item.max_new_tokens for item in items],
                audio_lengths=[int(item.audio.shape[0]) for item in items],
                language=language,
            )
        )
        if self.error is not None:
            raise self.error
        if len(self.outputs) < len(items):
            raise AssertionError("fake runtime does not have enough outputs")
        result = self.outputs[: len(items)]
        self.outputs = self.outputs[len(items) :]
        return result


def make_chunk(
    chunk_id: str,
    *,
    duration: float,
    start: float = 0.0,
) -> DecodedChunk:
    samples = round(duration * 16_000)
    waveform: NDArray[np.float32] = np.full(samples, 0.1, dtype=np.float32)
    return DecodedChunk(
        id=chunk_id,
        start=start,
        end=start + duration,
        duration=duration,
        waveform=waveform,
    )


def test_voxtral_adapter_batches_ordered_chunks_and_normalizes_text() -> None:
    runtime = FakeAdapterRuntime(
        [
            "  lang:ar  الأول  ",
            "<|im_start|><asr_text>الثاني<|im_end|>",
            "third",
        ]
    )
    chunks = [
        make_chunk("chunk-000", duration=0.5),
        make_chunk("chunk-001", duration=3.0, start=1.0),
        make_chunk("chunk-002", duration=30.0, start=5.0),
    ]

    results = VoxtralRealtimeAdapter().transcribe(
        chunks,
        runtime=runtime,
        language_hint="Arabic",
        options=AdapterOptions(batch_size=2),
        default_batch_size=8,
    )

    assert [call.item_count for call in runtime.calls] == [2, 1]
    assert [call.language for call in runtime.calls] == [None, None]
    assert runtime.calls[0].max_new_tokens == [39, 70]
    assert runtime.calls[1].max_new_tokens == [407]
    assert runtime.calls[0].audio_lengths == [
        chunks[0].waveform.shape[0],
        chunks[1].waveform.shape[0],
    ]
    assert results == [
        AdapterChunkResult(id="chunk-000", text="الأول", language="ar"),
        AdapterChunkResult(id="chunk-001", text="الثاني", language="ar"),
        AdapterChunkResult(id="chunk-002", text="third", language="ar"),
    ]


def test_voxtral_adapter_accepts_manifest_and_request_overrides() -> None:
    manifest = parse_manifest_adapter_options(
        "voxtral-realtime",
        {"batch_size": 3, "max_new_tokens": 111},
    )
    runtime = FakeAdapterRuntime(["one", "two", "three", "four"])
    chunks = [
        make_chunk("chunk-000", duration=1.0),
        make_chunk("chunk-001", duration=2.0, start=1.0),
        make_chunk("chunk-002", duration=3.0, start=3.0),
        make_chunk("chunk-003", duration=4.0, start=6.0),
    ]

    results = VoxtralRealtimeAdapter(manifest_options=manifest).transcribe(
        chunks,
        runtime=runtime,
        language_hint=None,
        options=AdapterOptions(),
        default_batch_size=3,
    )

    assert [call.item_count for call in runtime.calls] == [3, 1]
    assert [call.max_new_tokens for call in runtime.calls] == [
        [111, 111, 111],
        [111],
    ]
    assert [result.id for result in results] == [
        "chunk-000",
        "chunk-001",
        "chunk-002",
        "chunk-003",
    ]
    assert all(result.language is None for result in results)

    override_runtime = FakeAdapterRuntime(["a", "b", "c", "d"])
    override_results = VoxtralRealtimeAdapter(
        manifest_options=manifest
    ).transcribe(
        chunks,
        runtime=override_runtime,
        language_hint="ary",
        options=AdapterOptions(batch_size=1, max_new_tokens=77),
        default_batch_size=8,
    )

    assert [call.item_count for call in override_runtime.calls] == [1, 1, 1, 1]
    assert all(
        call.max_new_tokens == [77] for call in override_runtime.calls
    )
    assert all(result.language == "ary" for result in override_results)


def test_adapter_validates_language_hints_and_batch_size() -> None:
    runtime = FakeAdapterRuntime(["unused"])
    chunks = [make_chunk("chunk-000", duration=1.0)]

    with pytest.raises(InvalidLanguageError) as invalid:
        VoxtralRealtimeAdapter().transcribe(
            chunks,
            runtime=runtime,
            language_hint="english!",
            options=AdapterOptions(),
            default_batch_size=8,
        )
    assert invalid.value.status_code == 422
    assert invalid.value.retryable is False
    assert runtime.calls == []

    with pytest.raises(ValueError, match="default_batch_size"):
        VoxtralRealtimeAdapter().transcribe(
            chunks,
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=129,
        )

    with pytest.raises(ValueError, match="batch_size"):
        VoxtralRealtimeAdapter().transcribe(
            chunks,
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(batch_size=129),
            default_batch_size=8,
        )


def test_generic_adapter_uses_default_language_and_restricts_hints(
    tmp_path: Path,
) -> None:
    snapshot = validate_snapshot(
        write_generic_snapshot(tmp_path / "snapshot"),
        adapter="hf-generic",
    )
    manifest = parse_manifest_adapter_options(
        "hf-generic",
        {
            "supported_languages": ["ar", "en"],
            "default_language": "ar",
            "language_mode": "prompt",
        },
    )
    adapter = HfGenericAdapter(
        manifest_options=manifest,
        snapshot=snapshot,
    )
    chunks = [make_chunk("chunk-000", duration=1.0)]

    default_runtime = FakeAdapterRuntime(["مرحبا"])
    default_results = adapter.transcribe(
        chunks,
        runtime=default_runtime,
        language_hint=None,
        options=AdapterOptions(),
        default_batch_size=8,
    )
    assert default_runtime.calls[0].language == "ar"
    assert default_results[0].language == "ar"

    english_runtime = FakeAdapterRuntime(["hello"])
    english_results = adapter.transcribe(
        chunks,
        runtime=english_runtime,
        language_hint="English",
        options=AdapterOptions(),
        default_batch_size=8,
    )
    assert english_runtime.calls[0].language == "en"
    assert english_results[0].language == "en"

    with pytest.raises(UnsupportedLanguageError) as unsupported:
        adapter.transcribe(
            chunks,
            runtime=FakeAdapterRuntime(["unused"]),
            language_hint="fr",
            options=AdapterOptions(),
            default_batch_size=8,
        )
    assert unsupported.value.code == "unsupported_language"
    assert unsupported.value.retryable is False


def test_generic_adapter_language_mode_none_reports_hint_without_prompting(
    tmp_path: Path,
) -> None:
    snapshot = validate_snapshot(
        write_generic_snapshot(tmp_path / "snapshot"),
        adapter="hf-generic",
    )
    manifest = parse_manifest_adapter_options(
        "hf-generic",
        {
            "supported_languages": ["ar", "en"],
            "language_mode": "none",
        },
    )
    runtime = FakeAdapterRuntime(["marhaba"])
    results = HfGenericAdapter(
        manifest_options=manifest,
        snapshot=snapshot,
    ).transcribe(
        [make_chunk("chunk-000", duration=1.0)],
        runtime=runtime,
        language_hint="Arabic",
        options=AdapterOptions(),
        default_batch_size=8,
    )

    assert runtime.calls[0].language is None
    assert results[0].language == "ar"


def test_generic_adapter_validates_language_even_without_chunks(
    tmp_path: Path,
) -> None:
    snapshot = validate_snapshot(
        write_generic_snapshot(tmp_path / "snapshot"),
        adapter="hf-generic",
    )
    adapter = HfGenericAdapter(
        manifest_options=parse_manifest_adapter_options(
            "hf-generic", {"supported_languages": ["en"]}
        ),
        snapshot=snapshot,
    )

    with pytest.raises(UnsupportedLanguageError):
        adapter.transcribe(
            [],
            runtime=FakeAdapterRuntime(),
            language_hint="ar",
            options=AdapterOptions(),
            default_batch_size=8,
        )
    assert adapter.transcribe(
        [],
        runtime=FakeAdapterRuntime(),
        language_hint="en",
        options=AdapterOptions(),
        default_batch_size=8,
    ) == []


def test_adapter_classifies_runtime_errors() -> None:
    chunks = [make_chunk("chunk-000", duration=1.0)]

    with pytest.raises(DeterministicInferenceError) as invalid:
        VoxtralRealtimeAdapter().transcribe(
            chunks,
            runtime=FakeAdapterRuntime(error=ValueError("bad input")),
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=8,
        )
    assert invalid.value.status_code == 422
    assert invalid.value.code == "inference_invalid"
    assert invalid.value.retryable is False
    assert "bad input" not in invalid.value.message

    with pytest.raises(DeterministicInferenceError):
        VoxtralRealtimeAdapter().transcribe(
            chunks,
            runtime=FakeAdapterRuntime(error=TypeError("bad type")),
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=8,
        )

    class OutOfMemoryError(RuntimeError):
        pass

    for error, code in [
        (RuntimeError("CUDA exploded"), "inference_failed"),
        (MemoryError("oom"), "out_of_memory"),
        (OutOfMemoryError("CUDA out of memory"), "out_of_memory"),
    ]:
        with pytest.raises(RuntimeFailureError) as failure:
            VoxtralRealtimeAdapter().transcribe(
                chunks,
                runtime=FakeAdapterRuntime(error=error),
                language_hint=None,
                options=AdapterOptions(),
                default_batch_size=8,
            )
        assert failure.value.status_code == 503
        assert failure.value.code == code
        assert failure.value.retryable is True
        assert "exploded" not in failure.value.message


def test_adapter_rejects_runtime_output_count_mismatch() -> None:
    class MismatchedRuntime(FakeAdapterRuntime):
        def generate_batch(
            self,
            items: Sequence[GenerationItem],
            *,
            language: str | None,
        ) -> list[str]:
            return ["only-one"]

    runtime: Any = MismatchedRuntime()
    with pytest.raises(RuntimeFailureError, match="mismatched"):
        VoxtralRealtimeAdapter().transcribe(
            [
                make_chunk("chunk-000", duration=1.0),
                make_chunk("chunk-001", duration=1.0, start=1.0),
            ],
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=8,
        )


def test_create_adapter_handles_both_adapters_and_rejects_unknown(
    tmp_path: Path,
) -> None:
    assert isinstance(
        create_adapter("voxtral-realtime"), VoxtralRealtimeAdapter
    )
    snapshot = validate_snapshot(
        write_generic_snapshot(tmp_path / "snapshot"),
        adapter="hf-generic",
    )
    generic = create_adapter(
        "hf-generic",
        manifest_options=ManifestAdapterOptions(),
        snapshot=snapshot,
    )
    assert isinstance(generic, HfGenericAdapter)

    with pytest.raises(ValueError, match="unknown transformers5 adapter"):
        create_adapter("mystery")

    voxtral_snapshot = validate_snapshot(
        write_voxtral_snapshot(tmp_path / "voxtral"),
        adapter="voxtral-realtime",
    )
    with pytest.raises(ValueError, match="hf-generic snapshot"):
        HfGenericAdapter(snapshot=voxtral_snapshot)
