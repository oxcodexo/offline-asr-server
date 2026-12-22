"""Shared output parsing, language mapping, and text cleanup for qwen-hf adapters."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from asr_worker_qwen_hf.errors import InvalidAdapterOptionsError
from asr_worker_qwen_hf.languages import normalize_language

ASR_TEXT_MARKER = "<asr_text>"
DEFAULT_MAX_NEW_TOKENS_PER_SECOND = 10.0
DEFAULT_MAX_NEW_TOKENS_OVERHEAD = 16
MIN_MAX_NEW_TOKENS = 32
MAX_MAX_NEW_TOKENS = 512

QWEN_LANGUAGE_DISPLAY_BY_CODE: dict[str, str] = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "ro": "Romanian",
    "hu": "Hungarian",
    "mk": "Macedonian",
}
_QWEN_LANGUAGE_CODE_BY_DISPLAY = {
    display.lower(): code for code, display in QWEN_LANGUAGE_DISPLAY_BY_CODE.items()
}

_PROMPT_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")
_LEADING_ROLE_RE = re.compile(r"^(?:assistant|user|system)\s*\n", re.IGNORECASE)
_KNOWN_LANGUAGE_NAMES = sorted(
    set(QWEN_LANGUAGE_DISPLAY_BY_CODE.values()) | {"Darija"},
    key=len,
    reverse=True,
)
_KNOWN_LANGUAGE_PATTERN = "|".join(
    re.escape(name) for name in _KNOWN_LANGUAGE_NAMES
)
# Unknown language labels are accepted only when a boundary separates the
# label from the transcript (whitespace, end, or a new CamelCase word).
_UNKNOWN_LANGUAGE_PATTERN = r"[A-Z][a-z]+(?=[A-Z\s]|$)|[a-z]+(?=\s|$)"
_LANGUAGE_TOKEN_PATTERN = (
    rf"(?i:{_KNOWN_LANGUAGE_PATTERN})|{_UNKNOWN_LANGUAGE_PATTERN}"
)
_LANGUAGE_PREFIX_RE = re.compile(
    rf"^(?i:language)\s+(?P<lang>{_LANGUAGE_TOKEN_PATTERN})"
    r"\s*(?:<asr_text>)?\s*(?P<text>.*)$",
    re.DOTALL,
)
_LANGUAGE_META_RE = re.compile(
    rf"^(?i:language)\s+(?P<lang>{_LANGUAGE_TOKEN_PATTERN})"
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ParsedTranscript:
    language: str | None
    text: str


@dataclass(frozen=True)
class AdapterOptions:
    batch_size: int | None = None
    max_new_tokens: int | None = None
    max_new_tokens_per_second: float | None = None


def map_language_name(raw_name: str) -> str | None:
    """Map a model-emitted language name to a canonical language code."""

    cleaned = " ".join(raw_name.strip().lower().replace("_", " ").split())
    if not cleaned or cleaned == "none":
        return None
    display_code = _QWEN_LANGUAGE_CODE_BY_DISPLAY.get(cleaned)
    if display_code is not None:
        return display_code
    try:
        return normalize_language(cleaned)
    except ValueError:
        return None


def normalize_transcript_text(text: str) -> str:
    """Deterministically clean transcript text: NFC, marker removal, whitespace."""

    normalized = unicodedata.normalize("NFC", text)
    normalized = _PROMPT_TOKEN_RE.sub("", normalized)
    normalized = normalized.replace(ASR_TEXT_MARKER, "")
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


def strip_prompt_tokens(raw: str) -> str:
    """Remove protocol/prompt special tokens before parsing a language prefix."""

    cleaned = _PROMPT_TOKEN_RE.sub("", raw).strip()
    return _LEADING_ROLE_RE.sub("", cleaned, count=1).strip()


def _parsed_language(raw_language: str, text: str) -> ParsedTranscript:
    if raw_language.lower() == "none":
        return ParsedTranscript(language=None, text=text)
    return ParsedTranscript(
        language=map_language_name(raw_language),
        text=text,
    )


def parse_asr_text(
    raw: str, *, fallback_language: str | None = None
) -> ParsedTranscript:
    """Parse language-prefixed model output with or without the marker token."""

    cleaned = strip_prompt_tokens(raw)
    if not cleaned:
        return ParsedTranscript(language=fallback_language, text="")

    marker_index = cleaned.find(ASR_TEXT_MARKER)
    if marker_index >= 0:
        meta = cleaned[:marker_index].strip()
        text = normalize_transcript_text(
            cleaned[marker_index + len(ASR_TEXT_MARKER) :]
        )
        meta_match = _LANGUAGE_META_RE.match(meta)
        if meta_match is not None:
            return _parsed_language(meta_match.group("lang"), text)
        return ParsedTranscript(language=fallback_language, text=text)

    match = _LANGUAGE_PREFIX_RE.match(cleaned)
    if match is not None:
        return _parsed_language(
            match.group("lang"),
            normalize_transcript_text(match.group("text")),
        )

    return ParsedTranscript(
        language=fallback_language,
        text=normalize_transcript_text(cleaned),
    )


def parse_adapter_options(raw: Mapping[str, Any]) -> AdapterOptions:
    """Validate adapter_options for qwen-hf adapters."""

    unknown = sorted(
        set(raw) - {"batch_size", "max_new_tokens", "max_new_tokens_per_second"}
    )
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise InvalidAdapterOptionsError(f"Unsupported adapter option(s): {names}.")

    batch_size = raw.get("batch_size")
    if batch_size is not None and not (
        isinstance(batch_size, int)
        and not isinstance(batch_size, bool)
        and 1 <= batch_size <= 128
    ):
        raise InvalidAdapterOptionsError(
            "adapter option 'batch_size' must be an integer between 1 and 128."
        )

    max_new_tokens = raw.get("max_new_tokens")
    if max_new_tokens is not None and not (
        isinstance(max_new_tokens, int)
        and not isinstance(max_new_tokens, bool)
        and 1 <= max_new_tokens <= 4096
    ):
        raise InvalidAdapterOptionsError(
            "adapter option 'max_new_tokens' must be an integer between 1 and 4096."
        )

    max_new_tokens_per_second = raw.get("max_new_tokens_per_second")
    if max_new_tokens_per_second is not None:
        if (
            isinstance(max_new_tokens_per_second, bool)
            or not isinstance(max_new_tokens_per_second, (int, float))
            or not math.isfinite(float(max_new_tokens_per_second))
            or not 0 < float(max_new_tokens_per_second) <= 100
        ):
            raise InvalidAdapterOptionsError(
                "adapter option 'max_new_tokens_per_second' must be a number "
                "greater than 0 and at most 100."
            )
        max_new_tokens_per_second = float(max_new_tokens_per_second)

    return AdapterOptions(
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        max_new_tokens_per_second=max_new_tokens_per_second,
    )


def derive_max_new_tokens(duration_seconds: float, options: AdapterOptions) -> int:
    """Derive a bounded generation budget from chunk duration and options."""

    if duration_seconds <= 0:
        raise ValueError("chunk duration must be positive")
    if options.max_new_tokens is not None:
        return options.max_new_tokens
    per_second = (
        options.max_new_tokens_per_second
        if options.max_new_tokens_per_second is not None
        else DEFAULT_MAX_NEW_TOKENS_PER_SECOND
    )
    estimate = math.ceil(duration_seconds * per_second) + DEFAULT_MAX_NEW_TOKENS_OVERHEAD
    return max(MIN_MAX_NEW_TOKENS, min(MAX_MAX_NEW_TOKENS, estimate))
