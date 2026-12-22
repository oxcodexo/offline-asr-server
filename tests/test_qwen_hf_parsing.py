from __future__ import annotations

import pytest

from asr_worker_qwen_hf.errors import InvalidAdapterOptionsError
from asr_worker_qwen_hf.parsing import (
    AdapterOptions,
    ParsedTranscript,
    derive_max_new_tokens,
    map_language_name,
    normalize_transcript_text,
    parse_adapter_options,
    parse_asr_text,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "language Darija<asr_text>التلفون ديالي طاح",
            ParsedTranscript(language="ary", text="التلفون ديالي طاح"),
        ),
        (
            "language Darijaالتلفون ديالي طاح",
            ParsedTranscript(language="ary", text="التلفون ديالي طاح"),
        ),
        (
            "language Arabic<asr_text>مرحبا",
            ParsedTranscript(language="ar", text="مرحبا"),
        ),
        (
            "language Arabicمرحبا",
            ParsedTranscript(language="ar", text="مرحبا"),
        ),
        (
            "language English<asr_text>Hello world",
            ParsedTranscript(language="en", text="Hello world"),
        ),
        (
            "language Arabic<asr_text>",
            ParsedTranscript(language="ar", text=""),
        ),
        (
            "language None<asr_text>",
            ParsedTranscript(language=None, text=""),
        ),
        (
            "language Darija\ncontext line\n<asr_text>نص",
            ParsedTranscript(language="ary", text="نص"),
        ),
    ],
)
def test_fihria_language_prefix_parsing_handles_marker_presence(
    raw: str, expected: ParsedTranscript
) -> None:
    assert parse_asr_text(raw) == expected


def test_language_prefix_parser_matches_known_language_name_when_run_in() -> None:
    assert parse_asr_text("language EnglishHello world") == ParsedTranscript(
        language="en", text="Hello world"
    )
    assert parse_asr_text("language UrduHello world") == ParsedTranscript(
        language=None, text="Hello world"
    )
    assert parse_asr_text("language Urdu Hello world") == ParsedTranscript(
        language=None, text="Hello world"
    )


def test_marker_and_prompt_tokens_are_stripped_deterministically() -> None:
    raw = (
        "<|im_start|>assistant\n"
        "language Darija<asr_text>  التلفون\t ديالي\n"
        "  <|im_end|>"
    )
    assert parse_asr_text(raw) == ParsedTranscript(
        language="ary", text="التلفون ديالي"
    )


def test_plain_output_uses_fallback_language_and_nfc_cleanup() -> None:
    raw = "  cafe\u0301\tmaison  \n"
    assert parse_asr_text(raw, fallback_language="ary") == ParsedTranscript(
        language="ary", text="caf\u00e9 maison"
    )
    assert normalize_transcript_text("  a\r\n\tb  ") == "a b"


def test_language_none_with_text_keeps_text_but_unknown_language() -> None:
    assert parse_asr_text("language None<asr_text> only text ") == ParsedTranscript(
        language=None, text="only text"
    )


@pytest.mark.parametrize(
    ("raw_name", "expected"),
    [
        ("Darija", "ary"),
        ("moroccan_arabic", "ary"),
        ("Arabic", "ar"),
        ("French", "fr"),
        ("Cantonese", "yue"),
        ("None", None),
        ("Klingon", None),
    ],
)
def test_detected_language_names_map_to_canonical_codes(
    raw_name: str, expected: str | None
) -> None:
    assert map_language_name(raw_name) == expected


def test_adapter_options_accept_supported_controls() -> None:
    options = parse_adapter_options(
        {
            "batch_size": 2,
            "max_new_tokens": 64,
            "max_new_tokens_per_second": 12.5,
        }
    )
    assert options == AdapterOptions(
        batch_size=2,
        max_new_tokens=64,
        max_new_tokens_per_second=12.5,
    )
    assert parse_adapter_options({}) == AdapterOptions()


@pytest.mark.parametrize(
    "raw",
    [
        {"unknown": 1},
        {"batch_size": True},
        {"batch_size": 0},
        {"batch_size": 2.5},
        {"batch_size": 129},
        {"max_new_tokens": 0},
        {"max_new_tokens": 4097},
        {"max_new_tokens_per_second": 0},
        {"max_new_tokens_per_second": "fast"},
    ],
)
def test_adapter_options_reject_invalid_values(raw: dict[str, object]) -> None:
    with pytest.raises(InvalidAdapterOptionsError):
        parse_adapter_options(raw)


@pytest.mark.parametrize(
    ("duration", "options", "expected"),
    [
        (0.5, AdapterOptions(), 32),
        (3.0, AdapterOptions(), 46),
        (30.0, AdapterOptions(), 316),
        (120.0, AdapterOptions(), 512),
        (3.0, AdapterOptions(max_new_tokens=77), 77),
        (1.0, AdapterOptions(max_new_tokens_per_second=20.0), 36),
    ],
)
def test_max_new_tokens_is_derived_from_chunk_duration_and_options(
    duration: float, options: AdapterOptions, expected: int
) -> None:
    assert derive_max_new_tokens(duration, options) == expected


def test_max_new_tokens_rejects_non_positive_duration() -> None:
    with pytest.raises(ValueError):
        derive_max_new_tokens(0.0, AdapterOptions())
