from __future__ import annotations

from typing import Any

import pytest

from asr_worker_vllm.errors import (
    InvalidAdapterOptionsError,
    InvalidLanguageError,
    UnsupportedLanguageError,
)
from asr_worker_vllm.languages import (
    canonicalize_languages,
    normalize_language,
    normalize_language_hint,
)
from asr_worker_vllm.parsing import (
    VOXTRAL_LANGUAGE_DISPLAY_BY_CODE,
    AdapterOptions,
    ManifestAdapterOptions,
    normalize_transcript_text,
    normalize_voxtral_response_language,
    parse_adapter_options,
    parse_manifest_adapter_options,
    validate_voxtral_language,
)


def test_manifest_adapter_options_accept_supported_keys() -> None:
    parsed = parse_manifest_adapter_options({"batch_size": 4, "max_model_len": 16384})

    assert parsed == ManifestAdapterOptions(batch_size=4, max_model_len=16384)
    assert parse_manifest_adapter_options({}) == ManifestAdapterOptions()


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown": 1},
        {"batch_size": 0},
        {"batch_size": True},
        {"batch_size": 2.5},
        {"batch_size": 129},
        {"max_model_len": 0},
        {"max_model_len": True},
        {"max_model_len": 1_048_577},
    ],
)
def test_manifest_adapter_options_reject_invalid_values(
    raw: dict[str, Any],
) -> None:
    with pytest.raises(InvalidAdapterOptionsError) as excinfo:
        parse_manifest_adapter_options(raw)

    assert excinfo.value.code == "invalid_adapter_options"
    assert excinfo.value.status_code == 422
    assert excinfo.value.retryable is False


def test_request_adapter_options_accept_supported_controls() -> None:
    options = parse_adapter_options(
        {
            "batch_size": 2,
            "temperature": 0.25,
            "prompt": "voices",
            "max_completion_tokens": 128,
        }
    )

    assert options == AdapterOptions(
        batch_size=2,
        temperature=0.25,
        prompt="voices",
        max_completion_tokens=128,
    )
    assert parse_adapter_options({}) == AdapterOptions(prompt=None)
    assert parse_adapter_options({"prompt": ""}) == AdapterOptions(prompt=None)


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown": 1},
        {"batch_size": 0},
        {"batch_size": True},
        {"batch_size": 129},
        {"temperature": -0.1},
        {"temperature": 2.1},
        {"temperature": True},
        {"temperature": "hot"},
        {"prompt": 12},
        {"prompt": "x" * 4097},
        {"max_completion_tokens": 0},
        {"max_completion_tokens": True},
        {"max_completion_tokens": 32_769},
    ],
)
def test_request_adapter_options_reject_invalid_values(
    raw: dict[str, Any],
) -> None:
    with pytest.raises(InvalidAdapterOptionsError):
        parse_adapter_options(raw)


def test_supported_voxtral_language_set_is_the_eight_model_languages() -> None:
    assert set(VOXTRAL_LANGUAGE_DISPLAY_BY_CODE) == {
        "nl",
        "en",
        "fr",
        "de",
        "hi",
        "it",
        "pt",
        "es",
    }


@pytest.mark.parametrize(
    ("hint", "expected"),
    [
        (None, None),
        ("", None),
        ("   ", None),
        ("en", "en"),
        (" EN ", "en"),
        ("English", "en"),
        ("French", "fr"),
        ("Spanish", "es"),
        ("Portuguese", "pt"),
        ("Hindi", "hi"),
        ("German", "de"),
        ("Dutch", "nl"),
        ("Italian", "it"),
    ],
)
def test_language_hints_normalize_to_canonical_codes(
    hint: str | None, expected: str | None
) -> None:
    assert validate_voxtral_language(hint) == expected


@pytest.mark.parametrize("hint", ["english!", "e", "12", "english language"])
def test_invalid_language_hint_syntax_is_non_retryable_invalid_language(
    hint: str,
) -> None:
    with pytest.raises(InvalidLanguageError) as excinfo:
        validate_voxtral_language(hint)

    assert excinfo.value.code == "invalid_language"
    assert excinfo.value.status_code == 422
    assert excinfo.value.retryable is False


@pytest.mark.parametrize(
    "hint",
    ["ru", "zh", "ja", "ar", "Arabic", "ary", "Darija", "en-US"],
)
def test_unsupported_language_hints_are_rejected_with_supported_list(
    hint: str,
) -> None:
    with pytest.raises(UnsupportedLanguageError) as excinfo:
        validate_voxtral_language(hint)

    assert excinfo.value.code == "unsupported_language"
    assert excinfo.value.status_code == 422
    assert excinfo.value.retryable is False
    assert "supported languages" in str(excinfo.value)


@pytest.mark.parametrize(
    ("raw", "fallback", "expected"),
    [
        ("French", None, "fr"),
        ("English", "en", "en"),
        ("Italian", None, "it"),
        ("Arabic", "en", "en"),
        (" Russian ", "en", "en"),
        ("", "fr", "fr"),
        (None, "de", "de"),
        (123, "es", "es"),
        ("en-US", "nl", "nl"),
    ],
)
def test_response_language_normalization_uses_supported_fallback(
    raw: object, fallback: str | None, expected: str | None
) -> None:
    assert normalize_voxtral_response_language(raw, fallback=fallback) == expected


def test_transcript_cleanup_is_deterministic_and_unicode_normalized() -> None:
    cleaned = normalize_transcript_text(
        "  cafe\u0301\tmaison\n<|im_start|> assistant "
        "<|im_end|><asr_text>  voila  "
    )

    assert cleaned == "caf\u00e9 maison assistant voila"
    assert normalize_transcript_text("   ") == ""
    assert normalize_transcript_text("<asr_text><|endoftext|>") == ""
    assert normalize_transcript_text("a\r\n\tb") == "a b"


def test_language_alias_and_blank_helpers() -> None:
    assert normalize_language("Dutch") == "nl"
    assert normalize_language("moroccan_arabic") == "ary"
    assert normalize_language("en_US") == "en-us"
    assert normalize_language_hint(None) is None
    assert normalize_language_hint("   ") is None
    assert canonicalize_languages(["English", "en", "FR", "French"]) == ["en", "fr"]

    with pytest.raises(ValueError):
        normalize_language("")
    with pytest.raises(ValueError):
        normalize_language("not a language!")
