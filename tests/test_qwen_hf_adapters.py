from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from asr_worker_qwen_hf.adapters import (
    AdapterChunkResult,
    DecodedChunk,
    FihriaAdapter,
    MoulsotAdapter,
)
from asr_worker_qwen_hf.errors import (
    DeterministicInferenceError,
    InvalidLanguageError,
    RuntimeFailureError,
    UnsupportedLanguageError,
)
from asr_worker_qwen_hf.parsing import AdapterOptions
from asr_worker_qwen_hf.runtime import GenerationItem
from asr_worker_qwen_hf.snapshot import SnapshotInfo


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
    ) -> None:
        raise AssertionError("adapter tests use a preloaded runtime")

    def generate_batch(
        self,
        items: list[GenerationItem] | tuple[GenerationItem, ...],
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
    sample_count: int | None = None,
) -> DecodedChunk:
    samples = sample_count if sample_count is not None else round(duration * 16_000)
    waveform: NDArray[np.float32] = np.full(samples, 0.1, dtype=np.float32)
    return DecodedChunk(
        id=chunk_id,
        start=start,
        end=start + duration,
        duration=duration,
        waveform=waveform,
    )


def test_fihria_adapter_batches_ordered_chunks_and_derives_token_budgets() -> None:
    runtime = FakeAdapterRuntime(
        [
            "language Darija<asr_text>الأول",
            "language Darijaالثاني",
            "language Arabic<asr_text>ثالث",
            "language English<asr_text>fourth",
            "language Darijaخامس",
        ]
    )
    chunks = [
        make_chunk("chunk-000", duration=0.5),
        make_chunk("chunk-001", duration=3.0, start=1.0),
        make_chunk("chunk-002", duration=1.0, start=4.0),
        make_chunk("chunk-003", duration=30.0, start=5.0),
        make_chunk("chunk-004", duration=0.2, start=35.0),
    ]

    results = FihriaAdapter().transcribe(
        chunks,
        runtime=runtime,
        language_hint=None,
        options=AdapterOptions(batch_size=2),
        default_batch_size=8,
    )

    assert [call.item_count for call in runtime.calls] == [2, 2, 1]
    assert [call.language for call in runtime.calls] == [None, None, None]
    assert runtime.calls[0].max_new_tokens == [32, 46]
    assert runtime.calls[1].max_new_tokens == [32, 316]
    assert runtime.calls[2].max_new_tokens == [32]
    assert runtime.calls[0].audio_lengths == [
        chunks[0].waveform.shape[0],
        chunks[1].waveform.shape[0],
    ]
    assert results == [
        AdapterChunkResult(id="chunk-000", text="الأول", language="ary"),
        AdapterChunkResult(id="chunk-001", text="الثاني", language="ary"),
        AdapterChunkResult(id="chunk-002", text="ثالث", language="ar"),
        AdapterChunkResult(id="chunk-003", text="fourth", language="en"),
        AdapterChunkResult(id="chunk-004", text="خامس", language="ary"),
    ]


def test_adapter_request_options_override_batch_size_and_max_tokens() -> None:
    runtime = FakeAdapterRuntime(["one", "two", "three"])
    chunks = [
        make_chunk("chunk-000", duration=1.0),
        make_chunk("chunk-001", duration=2.0, start=1.0),
        make_chunk("chunk-002", duration=3.0, start=3.0),
    ]

    results = FihriaAdapter().transcribe(
        chunks,
        runtime=runtime,
        language_hint=None,
        options=AdapterOptions(batch_size=1, max_new_tokens=77),
        default_batch_size=8,
    )

    assert [call.item_count for call in runtime.calls] == [1, 1, 1]
    assert [call.max_new_tokens for call in runtime.calls] == [[77], [77], [77]]
    assert [result.id for result in results] == [
        "chunk-000",
        "chunk-001",
        "chunk-002",
    ]


def test_config_default_batch_size_is_used_when_options_do_not_override() -> None:
    runtime = FakeAdapterRuntime(["a", "b", "c"])
    chunks = [
        make_chunk("chunk-000", duration=1.0),
        make_chunk("chunk-001", duration=1.0, start=1.0),
        make_chunk("chunk-002", duration=1.0, start=2.0),
    ]

    FihriaAdapter().transcribe(
        chunks,
        runtime=runtime,
        language_hint=None,
        options=AdapterOptions(),
        default_batch_size=2,
    )

    assert [call.item_count for call in runtime.calls] == [2, 1]


def test_fihria_language_hint_mapping_honors_darija_and_other_languages() -> None:
    chunks = [make_chunk("chunk-000", duration=1.0)]

    runtime_darija = FakeAdapterRuntime(["نص"])
    darija_results = FihriaAdapter().transcribe(
        chunks,
        runtime=runtime_darija,
        language_hint="  DARIJA ",
        options=AdapterOptions(),
        default_batch_size=8,
    )
    assert runtime_darija.calls[0].language is None
    assert darija_results[0].language == "ary"

    runtime_arabic = FakeAdapterRuntime(["مرحبا"])
    arabic_results = FihriaAdapter().transcribe(
        chunks,
        runtime=runtime_arabic,
        language_hint="ar",
        options=AdapterOptions(),
        default_batch_size=8,
    )
    assert runtime_arabic.calls[0].language == "Arabic"
    assert arabic_results[0].language == "ar"

    runtime_english = FakeAdapterRuntime(["hello"])
    english_results = FihriaAdapter().transcribe(
        chunks,
        runtime=runtime_english,
        language_hint="English",
        options=AdapterOptions(),
        default_batch_size=8,
    )
    assert runtime_english.calls[0].language == "English"
    assert english_results[0].language == "en"

    runtime_ary = FakeAdapterRuntime(["language Darija<asr_text>سلام"])
    ary_results = FihriaAdapter().transcribe(
        chunks,
        runtime=runtime_ary,
        language_hint="ary",
        options=AdapterOptions(),
        default_batch_size=8,
    )
    assert runtime_ary.calls[0].language is None
    assert ary_results[0] == AdapterChunkResult(
        id="chunk-000", text="سلام", language="ary"
    )


def test_adapter_rejects_invalid_and_unsupported_language_hints() -> None:
    chunks = [make_chunk("chunk-000", duration=1.0)]
    runtime = FakeAdapterRuntime(["unused"])

    with pytest.raises(InvalidLanguageError) as invalid:
        FihriaAdapter().transcribe(
            chunks,
            runtime=runtime,
            language_hint="english!",
            options=AdapterOptions(),
            default_batch_size=8,
        )
    assert invalid.value.status_code == 422
    assert invalid.value.retryable is False

    with pytest.raises(UnsupportedLanguageError) as unsupported:
        FihriaAdapter().transcribe(
            chunks,
            runtime=runtime,
            language_hint="xx",
            options=AdapterOptions(),
            default_batch_size=8,
        )
    assert unsupported.value.code == "unsupported_language"
    assert unsupported.value.retryable is False


def test_moulsot_adapter_forces_arabic_by_default_and_reuses_cleanup() -> None:
    chunks = [
        make_chunk("chunk-000", duration=1.0),
        make_chunk("chunk-001", duration=1.5, start=1.0),
    ]
    runtime = FakeAdapterRuntime(
        [
            "  <|im_end|>سلام   عليكم <|endoftext|>",
            "language Arabic<asr_text>كيف الحال",
        ]
    )

    results = MoulsotAdapter().transcribe(
        chunks,
        runtime=runtime,
        language_hint=None,
        options=AdapterOptions(),
        default_batch_size=8,
    )

    assert runtime.calls[0].language == "Arabic"
    assert results == [
        AdapterChunkResult(id="chunk-000", text="سلام عليكم", language="ar"),
        AdapterChunkResult(id="chunk-001", text="كيف الحال", language="ar"),
    ]


def test_moulsot_adapter_honors_darija_hint_without_invalid_forced_language() -> None:
    runtime = FakeAdapterRuntime(["language Arabic<asr_text>كلام"])
    result = MoulsotAdapter().transcribe(
        [make_chunk("chunk-000", duration=1.0)],
        runtime=runtime,
        language_hint="ary",
        options=AdapterOptions(),
        default_batch_size=8,
    )

    assert runtime.calls[0].language is None
    assert result == [
        AdapterChunkResult(id="chunk-000", text="كلام", language="ar")
    ]


def test_moulsot_plain_output_uses_darija_fallback_for_darija_hint() -> None:
    runtime = FakeAdapterRuntime(["كلام"])
    result = MoulsotAdapter().transcribe(
        [make_chunk("chunk-000", duration=1.0)],
        runtime=runtime,
        language_hint="ary",
        options=AdapterOptions(),
        default_batch_size=8,
    )
    assert result[0].language == "ary"


def test_runtime_deterministic_exception_is_non_retryable() -> None:
    runtime = FakeAdapterRuntime(error=ValueError("bad input"))
    with pytest.raises(DeterministicInferenceError) as excinfo:
        FihriaAdapter().transcribe(
            [make_chunk("chunk-000", duration=1.0)],
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=8,
        )
    assert excinfo.value.status_code == 422
    assert excinfo.value.retryable is False


FakeCudaOutOfMemoryError = type("OutOfMemoryError", (RuntimeError,), {})


@pytest.mark.parametrize(
    ("error", "expected_code"),
    [
        (RuntimeError("CUDA exploded"), "inference_failed"),
        (MemoryError("oom"), "out_of_memory"),
        (FakeCudaOutOfMemoryError("CUDA out of memory"), "out_of_memory"),
    ],
)
def test_runtime_infrastructure_exception_is_retryable(
    error: Exception, expected_code: str
) -> None:
    runtime = FakeAdapterRuntime(error=error)
    with pytest.raises(RuntimeFailureError) as excinfo:
        FihriaAdapter().transcribe(
            [make_chunk("chunk-000", duration=1.0)],
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=8,
        )
    assert excinfo.value.status_code == 503
    assert excinfo.value.code == expected_code
    assert excinfo.value.retryable is True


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
    with pytest.raises(RuntimeFailureError):
        FihriaAdapter().transcribe(
            [
                make_chunk("chunk-000", duration=1.0),
                make_chunk("chunk-001", duration=1.0, start=1.0),
            ],
            runtime=runtime,
            language_hint=None,
            options=AdapterOptions(),
            default_batch_size=8,
        )
