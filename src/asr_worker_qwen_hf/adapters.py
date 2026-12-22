"""fihrIA and MoulSot adapters over the shared qwen-asr Transformers runtime."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from asr_contracts.languages import normalize_language_hint
from asr_worker_qwen_hf.errors import (
    InvalidLanguageError,
    RuntimeFailureError,
    UnsupportedLanguageError,
    classify_runtime_exception,
)
from asr_worker_qwen_hf.parsing import (
    QWEN_LANGUAGE_DISPLAY_BY_CODE,
    AdapterOptions,
    derive_max_new_tokens,
    parse_asr_text,
)
from asr_worker_qwen_hf.runtime import GenerationItem, QwenRuntime

DARIJA_CODE = "ary"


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


@dataclass(frozen=True)
class _LanguagePlan:
    force_language: str | None
    fallback_language: str | None


class QwenHfAdapter:
    """Shared chunk batching, language handling, and parsing for qwen-hf models."""

    adapter_name: str
    default_force_language: str | None = None
    default_fallback_language: str | None = None

    def _language_plan(self, language_hint: str | None) -> _LanguagePlan:
        try:
            code = normalize_language_hint(language_hint)
        except ValueError:
            raise InvalidLanguageError(
                "language hint must be an ISO-style language code or known language name."
            ) from None
        if code is None:
            return _LanguagePlan(
                force_language=self.default_force_language,
                fallback_language=self.default_fallback_language,
            )
        if code == DARIJA_CODE:
            # qwen-asr 0.0.6 cannot validate a forced "Darija" language name.
            return _LanguagePlan(
                force_language=None,
                fallback_language=DARIJA_CODE,
            )
        display_name = QWEN_LANGUAGE_DISPLAY_BY_CODE.get(code)
        if display_name is None:
            raise UnsupportedLanguageError(
                "language hint is not supported by this qwen-hf adapter."
            )
        return _LanguagePlan(
            force_language=display_name,
            fallback_language=code,
        )

    def validate_language_hint(self, language_hint: str | None) -> None:
        """Validate and normalize a language hint before loading audio."""

        self._language_plan(language_hint)

    def transcribe(
        self,
        chunks: Sequence[DecodedChunk],
        *,
        runtime: QwenRuntime,
        language_hint: str | None,
        options: AdapterOptions,
        default_batch_size: int,
    ) -> list[AdapterChunkResult]:
        if chunks and not 1 <= default_batch_size <= 128:
            raise ValueError("default_batch_size must be between 1 and 128")
        plan = self._language_plan(language_hint)
        batch_size = options.batch_size or default_batch_size
        results: list[AdapterChunkResult] = []

        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset : offset + batch_size]
            items = [
                GenerationItem(
                    audio=chunk.waveform,
                    max_new_tokens=derive_max_new_tokens(chunk.duration, options),
                )
                for chunk in batch
            ]
            try:
                raw_outputs = runtime.generate_batch(
                    items,
                    language=plan.force_language,
                )
            except Exception as exc:
                raise classify_runtime_exception(exc) from None
            if len(raw_outputs) != len(batch):
                raise RuntimeFailureError(
                    "The inference runtime returned a mismatched number of chunks."
                )
            for chunk, raw in zip(batch, raw_outputs, strict=True):
                parsed = parse_asr_text(
                    raw,
                    fallback_language=plan.fallback_language,
                )
                results.append(
                    AdapterChunkResult(
                        id=chunk.id,
                        text=parsed.text,
                        language=parsed.language,
                    )
                )
        return results


class FihriaAdapter(QwenHfAdapter):
    """fihrIA-ASR adapter using the snapshot tokenizer and language-prefix parsing."""

    adapter_name = "fihria"


class MoulsotAdapter(QwenHfAdapter):
    """MoulSot v0.3 adapter sharing the qwen-asr pipeline and output cleanup."""

    adapter_name = "moulsot"
    default_force_language = "Arabic"
    default_fallback_language = "ar"


ADAPTER_TYPES: dict[str, type[QwenHfAdapter]] = {
    "fihria": FihriaAdapter,
    "moulsot": MoulsotAdapter,
}


def create_adapter(name: str) -> QwenHfAdapter:
    adapter_type = ADAPTER_TYPES.get(name)
    if adapter_type is None:
        known = ", ".join(sorted(ADAPTER_TYPES))
        raise ValueError(f"unknown qwen-hf adapter {name!r}; known adapters: {known}")
    return adapter_type()


__all__ = [
    "ADAPTER_TYPES",
    "AdapterChunkResult",
    "DecodedChunk",
    "FihriaAdapter",
    "MoulsotAdapter",
    "QwenHfAdapter",
    "create_adapter",
]
