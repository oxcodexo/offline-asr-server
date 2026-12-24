"""Voxtral adapter over the loopback vLLM transcription endpoint."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

from asr_worker_vllm.audio import ChunkAudio
from asr_worker_vllm.errors import classify_runtime_exception
from asr_worker_vllm.parsing import (
    AdapterOptions,
    normalize_transcript_text,
    normalize_voxtral_response_language,
    validate_voxtral_language,
)
from asr_worker_vllm.runtime import VllmRuntimeLike


@dataclass(frozen=True)
class AdapterChunkResult:
    id: str
    text: str
    language: str | None


class VoxtralVllmAdapter:
    """Transcribe ordered chunks with bounded concurrency and ordered results."""

    def validate_language_hint(self, language_hint: str | None) -> str | None:
        """Validate and normalize a language hint before loading audio."""

        return validate_voxtral_language(language_hint)

    def transcribe(
        self,
        chunks: Sequence[ChunkAudio],
        *,
        runtime: VllmRuntimeLike,
        language_hint: str | None,
        options: AdapterOptions,
        default_batch_size: int,
    ) -> list[AdapterChunkResult]:
        if not 1 <= default_batch_size <= 128:
            raise ValueError("default_batch_size must be between 1 and 128")
        language = validate_voxtral_language(language_hint)
        concurrency = options.batch_size or default_batch_size
        if not chunks:
            return []

        def transcribe_one(chunk: ChunkAudio) -> AdapterChunkResult:
            try:
                result = runtime.transcribe_chunk(
                    chunk,
                    language=language,
                    options=options,
                )
            except Exception as exc:
                raise classify_runtime_exception(exc) from None
            return AdapterChunkResult(
                id=chunk.id,
                text=normalize_transcript_text(result.text),
                language=normalize_voxtral_response_language(
                    result.language, fallback=language
                ),
            )

        with ThreadPoolExecutor(
            max_workers=concurrency, thread_name_prefix="vllm-chunk"
        ) as executor:
            futures = [executor.submit(transcribe_one, chunk) for chunk in chunks]
            results: list[AdapterChunkResult] = []
            try:
                for future in futures:
                    results.append(future.result())
            except BaseException:
                for pending in futures:
                    pending.cancel()
                raise
        return results


__all__ = ["AdapterChunkResult", "VoxtralVllmAdapter"]
