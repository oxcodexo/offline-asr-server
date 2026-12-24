"""Option parsing, language mapping, and transcript cleanup for Voxtral."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from asr_worker_vllm.errors import (
    InvalidAdapterOptionsError,
    InvalidLanguageError,
    UnsupportedLanguageError,
)
from asr_worker_vllm.languages import normalize_language, normalize_language_hint

MAX_BATCH_SIZE = 128
MAX_MAX_MODEL_LEN = 1_048_576
MAX_PROMPT_CHARACTERS = 4096
MAX_COMPLETION_TOKENS = 32_768

VOXTRAL_LANGUAGE_DISPLAY_BY_CODE: dict[str, str] = {
    "ar": "Arabic",
    "nl": "Dutch",
    "en": "English",
    "fr": "French",
    "de": "German",
    "hi": "Hindi",
    "it": "Italian",
    "pt": "Portuguese",
    "es": "Spanish",
}

_PROMPT_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ManifestAdapterOptions:
    """Adapter options declared in the manifest and applied at worker startup."""

    batch_size: int | None = None
    max_model_len: int | None = None


@dataclass(frozen=True)
class AdapterOptions:
    """Per-request adapter options forwarded to the internal vLLM endpoint."""

    batch_size: int | None = None
    temperature: float | None = None
    prompt: str | None = None
    max_completion_tokens: int | None = None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_batch_size(value: Any) -> int:
    if not _is_int(value) or not 1 <= value <= MAX_BATCH_SIZE:
        raise InvalidAdapterOptionsError(
            f"adapter option 'batch_size' must be an integer between 1 and {MAX_BATCH_SIZE}."
        )
    return int(value)


def parse_manifest_adapter_options(
    raw: Mapping[str, Any],
) -> ManifestAdapterOptions:
    """Validate manifest adapter options consumed at worker startup."""

    unknown = sorted(set(raw) - {"batch_size", "max_model_len"})
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise InvalidAdapterOptionsError(
            f"Unsupported adapter option(s): {names}."
        )
    batch_size = raw.get("batch_size")
    if batch_size is not None:
        batch_size = _validate_batch_size(batch_size)

    max_model_len = raw.get("max_model_len")
    if max_model_len is not None and (
        not _is_int(max_model_len)
        or not 1 <= max_model_len <= MAX_MAX_MODEL_LEN
    ):
        raise InvalidAdapterOptionsError(
            "adapter option 'max_model_len' must be an integer between 1 and "
            f"{MAX_MAX_MODEL_LEN}."
        )
    return ManifestAdapterOptions(
        batch_size=batch_size,
        max_model_len=max_model_len,
    )


def parse_adapter_options(raw: Mapping[str, Any]) -> AdapterOptions:
    """Validate per-request adapter_options for Voxtral vLLM transcription."""

    unknown = sorted(
        set(raw) - {"batch_size", "temperature", "prompt", "max_completion_tokens"}
    )
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise InvalidAdapterOptionsError(
            f"Unsupported adapter option(s): {names}."
        )
    batch_size = raw.get("batch_size")
    if batch_size is not None:
        batch_size = _validate_batch_size(batch_size)

    temperature = raw.get("temperature")
    if temperature is not None:
        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not math.isfinite(float(temperature))
            or not 0.0 <= float(temperature) <= 2.0
        ):
            raise InvalidAdapterOptionsError(
                "adapter option 'temperature' must be a number between 0 and 2."
            )
        temperature = float(temperature)

    prompt = raw.get("prompt")
    if prompt is not None:
        if not isinstance(prompt, str):
            raise InvalidAdapterOptionsError(
                "adapter option 'prompt' must be a string."
            )
        if len(prompt) > MAX_PROMPT_CHARACTERS:
            raise InvalidAdapterOptionsError(
                "adapter option 'prompt' must be at most "
                f"{MAX_PROMPT_CHARACTERS} characters."
            )
        prompt = prompt if prompt else None

    max_completion_tokens = raw.get("max_completion_tokens")
    if max_completion_tokens is not None and (
        not _is_int(max_completion_tokens)
        or not 1 <= max_completion_tokens <= MAX_COMPLETION_TOKENS
    ):
        raise InvalidAdapterOptionsError(
            "adapter option 'max_completion_tokens' must be an integer between 1 "
            f"and {MAX_COMPLETION_TOKENS}."
        )
    return AdapterOptions(
        batch_size=batch_size,
        temperature=temperature,
        prompt=prompt,
        max_completion_tokens=max_completion_tokens,
    )


def validate_voxtral_language(language_hint: str | None) -> str | None:
    """Validate an optional language hint against Voxtral's supported codes."""

    try:
        code = normalize_language_hint(language_hint)
    except ValueError:
        raise InvalidLanguageError(
            "language hint must be an ISO-style language code or known language name."
        ) from None
    if code is None:
        return None
    if code not in VOXTRAL_LANGUAGE_DISPLAY_BY_CODE:
        supported = ", ".join(sorted(VOXTRAL_LANGUAGE_DISPLAY_BY_CODE))
        raise UnsupportedLanguageError(
            f"language hint {code!r} is not supported by Voxtral; "
            f"supported languages: {supported}."
        )
    return code


def normalize_voxtral_response_language(
    raw_language: Any, *, fallback: str | None
) -> str | None:
    """Normalize a vLLM language field to a canonical supported code."""

    if isinstance(raw_language, str) and raw_language.strip():
        try:
            code = normalize_language(raw_language)
        except ValueError:
            return fallback
        if code in VOXTRAL_LANGUAGE_DISPLAY_BY_CODE:
            return code
    return fallback


def normalize_transcript_text(text: str) -> str:
    """Deterministically clean transcript text: NFC, special tokens, whitespace."""

    normalized = unicodedata.normalize("NFC", text)
    normalized = _PROMPT_TOKEN_RE.sub("", normalized)
    normalized = normalized.replace("<asr_text>", "")
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


__all__ = [
    "AdapterOptions",
    "ManifestAdapterOptions",
    "VOXTRAL_LANGUAGE_DISPLAY_BY_CODE",
    "normalize_transcript_text",
    "normalize_voxtral_response_language",
    "parse_adapter_options",
    "parse_manifest_adapter_options",
    "validate_voxtral_language",
]
