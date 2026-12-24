"""Voxtral Realtime and generic Hugging Face Transformers adapters."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from asr_worker_transformers5.errors import (
    InvalidLanguageError,
    RuntimeFailureError,
    UnsupportedLanguageError,
    classify_runtime_exception,
)
from asr_worker_transformers5.languages import normalize_language_hint
from asr_worker_transformers5.parsing import (
    ADAPTER_HF_GENERIC,
    ADAPTER_VOXTRAL_REALTIME,
    MAX_BATCH_SIZE,
    AdapterOptions,
    ManifestAdapterOptions,
    derive_max_new_tokens,
    normalize_transcript_text,
)
from asr_worker_transformers5.runtime import (
    GenerationItem,
    Transformers5RuntimeLike,
)
from asr_worker_transformers5.snapshot import SnapshotInfo


@dataclass(frozen=True)
class DecodedChunk:
    id: str
    start: float
    end: float
    duration: float
    waveform: NDArray[np.float32]


@dataclass(frozen=True)
class AdapterChunkResult:
    id: str
    text: str
    language: str | None


def _normalize_language_hint(language_hint: str | None) -> str | None:
    try:
        return normalize_language_hint(language_hint)
    except ValueError:
        raise InvalidLanguageError(
            "language hint must be an ISO-style language code or known language name."
        ) from None


class _ChunkAdapterBase:
    """Shared ordered chunk batching, token budgets, and failure classification."""

    def __init__(
        self, *, manifest_options: ManifestAdapterOptions | None = None
    ) -> None:
        self._manifest_options = (
            manifest_options
            if manifest_options is not None
            else ManifestAdapterOptions()
        )

    def validate_language_hint(self, language_hint: str | None) -> None:
        raise NotImplementedError

    def _language_plan(
        self, language_hint: str | None
    ) -> tuple[str | None, str | None]:
        raise NotImplementedError

    def transcribe(
        self,
        chunks: Sequence[DecodedChunk],
        *,
        runtime: Transformers5RuntimeLike,
        language_hint: str | None,
        options: AdapterOptions,
        default_batch_size: int,
    ) -> list[AdapterChunkResult]:
        if chunks:
            if not 1 <= default_batch_size <= MAX_BATCH_SIZE:
                raise ValueError(
                    f"default_batch_size must be between 1 and {MAX_BATCH_SIZE}"
                )
            if options.batch_size is not None and not (
                1 <= options.batch_size <= MAX_BATCH_SIZE
            ):
                raise ValueError(
                    f"batch_size must be between 1 and {MAX_BATCH_SIZE}"
                )
        prompt_language, result_language = self._language_plan(language_hint)
        batch_size = options.batch_size or default_batch_size
        results: list[AdapterChunkResult] = []

        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset : offset + batch_size]
            items = [
                GenerationItem(
                    audio=chunk.waveform,
                    max_new_tokens=derive_max_new_tokens(
                        chunk.duration,
                        self._manifest_options,
                        options,
                    ),
                )
                for chunk in batch
            ]
            try:
                raw_outputs = runtime.generate_batch(
                    items,
                    language=prompt_language,
                )
            except Exception as exc:
                raise classify_runtime_exception(exc) from None
            if len(raw_outputs) != len(batch):
                raise RuntimeFailureError(
                    "The inference runtime returned a mismatched number of chunks."
                )
            for chunk, raw in zip(batch, raw_outputs, strict=True):
                results.append(
                    AdapterChunkResult(
                        id=chunk.id,
                        text=normalize_transcript_text(str(raw)),
                        language=result_language,
                    )
                )
        return results


class VoxtralRealtimeAdapter(_ChunkAdapterBase):
    """Offline batch adapter for Voxtral Realtime 2602 and Arabic fine-tune."""

    def validate_language_hint(self, language_hint: str | None) -> None:
        _normalize_language_hint(language_hint)

    def _language_plan(
        self, language_hint: str | None
    ) -> tuple[str | None, str | None]:
        normalized = _normalize_language_hint(language_hint)
        # The offline Voxtral Realtime processor does not accept a language
        # prompt; a validated hint is reported as the result language metadata.
        return None, normalized


class HfGenericAdapter(_ChunkAdapterBase):
    """Manifest-configured adapter for supported Hugging Face ASR snapshots."""

    def __init__(
        self,
        *,
        manifest_options: ManifestAdapterOptions | None = None,
        snapshot: SnapshotInfo | None = None,
    ) -> None:
        super().__init__(manifest_options=manifest_options)
        if snapshot is not None and snapshot.adapter != ADAPTER_HF_GENERIC:
            raise ValueError("HfGenericAdapter requires an hf-generic snapshot")

    def _normalize_and_check_hint(self, language_hint: str | None) -> str | None:
        code = _normalize_language_hint(language_hint)
        supported = self._manifest_options.supported_languages
        if code is not None and supported and code not in supported:
            allowed = ", ".join(supported)
            raise UnsupportedLanguageError(
                f"language hint {code!r} is not supported by this model; "
                f"supported languages: {allowed}."
            )
        return code

    def validate_language_hint(self, language_hint: str | None) -> None:
        self._normalize_and_check_hint(language_hint)

    def _language_plan(
        self, language_hint: str | None
    ) -> tuple[str | None, str | None]:
        code = self._normalize_and_check_hint(language_hint)
        options = self._manifest_options
        if options.language_mode == "prompt":
            prompt_language = (
                code if code is not None else options.default_language
            )
            result_language = prompt_language
        else:
            prompt_language = None
            result_language = code
        return prompt_language, result_language


ADAPTER_TYPES: dict[str, type[_ChunkAdapterBase]] = {
    ADAPTER_VOXTRAL_REALTIME: VoxtralRealtimeAdapter,
    ADAPTER_HF_GENERIC: HfGenericAdapter,
}


def create_adapter(
    name: str,
    *,
    manifest_options: ManifestAdapterOptions | None = None,
    snapshot: SnapshotInfo | None = None,
) -> _ChunkAdapterBase:
    if name == ADAPTER_HF_GENERIC:
        return HfGenericAdapter(
            manifest_options=manifest_options,
            snapshot=snapshot,
        )
    adapter_type = ADAPTER_TYPES.get(name)
    if adapter_type is None:
        known = ", ".join(sorted(ADAPTER_TYPES))
        raise ValueError(
            f"unknown transformers5 adapter {name!r}; known adapters: {known}"
        )
    return adapter_type(manifest_options=manifest_options)


__all__ = [
    "ADAPTER_TYPES",
    "AdapterChunkResult",
    "DecodedChunk",
    "HfGenericAdapter",
    "MAX_BATCH_SIZE",
    "VoxtralRealtimeAdapter",
    "create_adapter",
]
