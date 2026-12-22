"""Canonical language-code normalization shared by the manifest and API."""

from __future__ import annotations

from asr_contracts.languages import (
    LANGUAGE_ALIASES,
    LANGUAGE_CODE_PATTERN,
    canonicalize_languages,
    normalize_language,
    normalize_language_hint,
)

__all__ = [
    "LANGUAGE_ALIASES",
    "LANGUAGE_CODE_PATTERN",
    "canonicalize_languages",
    "normalize_language",
    "normalize_language_hint",
]
