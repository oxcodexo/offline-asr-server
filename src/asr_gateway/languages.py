"""Canonical language-code normalization shared by the manifest and API."""

from __future__ import annotations

import re
from collections.abc import Iterable

LANGUAGE_CODE_PATTERN = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})*$")

LANGUAGE_ALIASES: dict[str, str] = {
    "arabic": "ar",
    "chinese": "zh",
    "darija": "ary",
    "dutch": "nl",
    "english": "en",
    "french": "fr",
    "german": "de",
    "hindi": "hi",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "mandarin": "zh",
    "moroccan arabic": "ary",
    "portuguese": "pt",
    "russian": "ru",
    "spanish": "es",
}


def normalize_language(value: str) -> str:
    """Return a canonical lowercase ISO 639/BCP-47-style language code."""

    cleaned = " ".join(value.strip().lower().replace("_", " ").split())
    if not cleaned:
        raise ValueError("language code must not be empty")
    alias = LANGUAGE_ALIASES.get(cleaned)
    if alias is not None:
        return alias
    candidate = cleaned.replace(" ", "-")
    if not LANGUAGE_CODE_PATTERN.fullmatch(candidate):
        raise ValueError(
            f"language {value!r} must be an ISO 639-1/BCP-47 style code "
            "or a known language name"
        )
    return candidate


def normalize_language_hint(value: str | None) -> str | None:
    """Normalize an optional request language hint; blank hints mean absent."""

    if value is None:
        return None
    if not value.strip():
        return None
    return normalize_language(value)


def canonicalize_languages(values: Iterable[str]) -> list[str]:
    """Normalize declared manifest languages and remove duplicates."""

    canonical: list[str] = []
    for value in values:
        code = normalize_language(value)
        if code not in canonical:
            canonical.append(code)
    return canonical
