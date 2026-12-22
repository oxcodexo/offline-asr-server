"""Canonical language-code normalization shared by the qwen-hf worker modules."""

from __future__ import annotations

import re
from collections.abc import Iterable

LANGUAGE_CODE_PATTERN = re.compile(r"^[a-z]{2,3}(?:-[a-z0-9]{2,8})*$")

LANGUAGE_ALIASES: dict[str, str] = {
    "arabic": "ar",
    "cantonese": "yue",
    "chinese": "zh",
    "czech": "cs",
    "danish": "da",
    "darija": "ary",
    "dutch": "nl",
    "english": "en",
    "filipino": "fil",
    "finnish": "fi",
    "french": "fr",
    "german": "de",
    "greek": "el",
    "hindi": "hi",
    "hungarian": "hu",
    "indonesian": "id",
    "italian": "it",
    "japanese": "ja",
    "korean": "ko",
    "macedonian": "mk",
    "malay": "ms",
    "mandarin": "zh",
    "moroccan arabic": "ary",
    "persian": "fa",
    "polish": "pl",
    "portuguese": "pt",
    "romanian": "ro",
    "russian": "ru",
    "spanish": "es",
    "swedish": "sv",
    "thai": "th",
    "turkish": "tr",
    "vietnamese": "vi",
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


__all__ = [
    "LANGUAGE_ALIASES",
    "LANGUAGE_CODE_PATTERN",
    "canonicalize_languages",
    "normalize_language",
    "normalize_language_hint",
]
