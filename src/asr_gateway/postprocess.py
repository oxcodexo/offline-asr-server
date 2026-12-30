"""Deterministic transcript post-processing seam shared by streaming finals.

Ticket 06 establishes the seam and guarantees that the worker's raw transcript
is always preserved separately from processed text. The full vocabulary,
replacement, cleanup, and hallucination-loop stages are implemented by the
post-processing pipeline ticket; until then the default processor is an
identity pass that reports ``applied = False``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class ProcessingResult:
    """Processed transcript plus the untouched worker transcript."""

    raw_text: str
    text: str
    applied: bool
    stages: tuple[str, ...] = ()
    processor: str = "identity"

    def metadata(self) -> dict[str, object]:
        return {
            "applied": self.applied,
            "stages": list(self.stages),
            "processor": self.processor,
        }


class PostProcessor(Protocol):
    """Pluggable deterministic final-transcript processor."""

    def process(
        self,
        text: str,
        *,
        model_id: str,
        language: str | None = None,
    ) -> ProcessingResult: ...


class IdentityPostProcessor:
    """Default no-op processor that preserves raw text verbatim."""

    name = "identity"

    def process(
        self,
        text: str,
        *,
        model_id: str,
        language: str | None = None,
    ) -> ProcessingResult:
        del model_id, language
        return ProcessingResult(
            raw_text=text,
            text=text,
            applied=False,
            stages=(),
            processor=self.name,
        )


def process_final_text(
    processor: PostProcessor,
    raw_text: str,
    *,
    model_id: str,
    language: str | None = None,
) -> ProcessingResult:
    """Apply a processor while guaranteeing raw-text preservation.

    A processor failure never drops or rewrites the raw worker transcript; it
    falls back to the identity result with an explicit error stage.
    """

    try:
        result = processor.process(raw_text, model_id=model_id, language=language)
    except Exception:
        return ProcessingResult(
            raw_text=raw_text,
            text=raw_text,
            applied=False,
            stages=("error",),
            processor=getattr(processor, "name", type(processor).__name__),
        )
    if result.raw_text != raw_text:
        # A processor must never rewrite the raw transcript it was handed.
        result = ProcessingResult(
            raw_text=raw_text,
            text=result.text,
            applied=result.applied,
            stages=result.stages,
            processor=result.processor,
        )
    return result


def processing_stages(result: ProcessingResult) -> Sequence[str]:
    return result.stages


__all__ = [
    "IdentityPostProcessor",
    "PostProcessor",
    "ProcessingResult",
    "process_final_text",
    "processing_stages",
]
