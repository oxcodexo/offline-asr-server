from __future__ import annotations

import pytest

from asr_worker_transformers5.errors import InvalidAdapterOptionsError
from asr_worker_transformers5.languages import (
    canonicalize_languages,
    normalize_language,
    normalize_language_hint,
)
from asr_worker_transformers5.parsing import (
    AdapterOptions,
    ManifestAdapterOptions,
    derive_max_new_tokens,
    normalize_transcript_text,
    parse_adapter_options,
    parse_manifest_adapter_options,
)


def test_voxtral_manifest_options_accept_common_generation_controls() -> None:
    options = parse_manifest_adapter_options(
        "voxtral-realtime",
        {
            "batch_size": 4,
            "max_new_tokens": 256,
            "max_new_tokens_per_second": 15.0,
        },
    )

    assert options == ManifestAdapterOptions(
        batch_size=4,
        max_new_tokens=256,
        max_new_tokens_per_second=15.0,
    )


def test_generic_manifest_options_accept_model_and_language_settings() -> None:
    options = parse_manifest_adapter_options(
        "hf-generic",
        {
            "batch_size": 2,
            "max_new_tokens": 128,
            "max_new_tokens_per_second": 10.0,
            "dtype": "float16",
            "model_task": "seq2seq",
            "model_attn_implementation": "sdpa",
            "processor_sampling_rate": 16_000,
            "processor_padding": False,
            "language_mode": "prompt",
            "default_language": "Arabic",
            "supported_languages": ["AR", "French", "ar"],
            "trust_local_code": True,
        },
    )

    assert options == ManifestAdapterOptions(
        batch_size=2,
        max_new_tokens=128,
        max_new_tokens_per_second=10.0,
        dtype="float16",
        model_task="seq2seq",
        model_attn_implementation="sdpa",
        processor_padding=False,
        language_mode="prompt",
        default_language="ar",
        supported_languages=("ar", "fr"),
        trust_local_code=True,
    )
    assert parse_manifest_adapter_options("hf-generic", {}) == (
        ManifestAdapterOptions()
    )


def test_generic_language_mode_none_disallows_default_language() -> None:
    options = parse_manifest_adapter_options(
        "hf-generic",
        {
            "language_mode": "none",
            "supported_languages": ["en", "fr"],
        },
    )
    assert options.language_mode == "none"
    assert options.default_language is None

    with pytest.raises(InvalidAdapterOptionsError, match="default_language"):
        parse_manifest_adapter_options(
            "hf-generic",
            {"language_mode": "none", "default_language": "en"},
        )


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
        {"max_new_tokens_per_second": 101},
        {"max_new_tokens_per_second": "fast"},
        {"max_new_tokens_per_second": float("nan")},
    ],
)
def test_common_manifest_options_reject_invalid_values(
    raw: dict[str, object],
) -> None:
    for adapter in ("voxtral-realtime", "hf-generic"):
        with pytest.raises(InvalidAdapterOptionsError):
            parse_manifest_adapter_options(adapter, raw)


def test_voxtral_manifest_options_reject_generic_only_keys() -> None:
    for key, value in [
        ("dtype", "float16"),
        ("model_task", "seq2seq"),
        ("language_mode", "none"),
        ("trust_local_code", True),
    ]:
        with pytest.raises(InvalidAdapterOptionsError, match=key):
            parse_manifest_adapter_options("voxtral-realtime", {key: value})


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        ({"dtype": "bfloat64"}, "dtype"),
        ({"dtype": 1}, "dtype"),
        ({"model_task": "streaming"}, "model_task"),
        ({"model_attn_implementation": "flash"}, "model_attn_implementation"),
        ({"processor_sampling_rate": 8_000}, "processor_sampling_rate"),
        ({"processor_sampling_rate": True}, "processor_sampling_rate"),
        ({"processor_padding": "yes"}, "processor_padding"),
        ({"language_mode": "auto"}, "language_mode"),
        ({"default_language": "not a language!"}, "default_language"),
        ({"default_language": ""}, "default_language"),
        ({"supported_languages": "en"}, "supported_languages"),
        ({"supported_languages": ["en", ""]}, "supported_languages"),
        ({"supported_languages": ["english!"]}, "supported_languages"),
        ({"supported_languages": [1]}, "supported_languages"),
        (
            {"supported_languages": ["en"], "default_language": "fr"},
            "included in 'supported_languages'",
        ),
        ({"trust_local_code": "yes"}, "trust_local_code"),
    ],
)
def test_generic_manifest_options_reject_invalid_values(
    raw: dict[str, object], match: str
) -> None:
    with pytest.raises(InvalidAdapterOptionsError, match=match):
        parse_manifest_adapter_options("hf-generic", raw)


def test_unknown_manifest_adapter_is_rejected() -> None:
    with pytest.raises(InvalidAdapterOptionsError, match="Unknown adapter"):
        parse_manifest_adapter_options("mystery", {})


def test_request_adapter_options_validate_generation_controls_only() -> None:
    assert parse_adapter_options(
        {
            "batch_size": 2,
            "max_new_tokens": 64,
            "max_new_tokens_per_second": 12.5,
        }
    ) == AdapterOptions(
        batch_size=2,
        max_new_tokens=64,
        max_new_tokens_per_second=12.5,
    )
    assert parse_adapter_options({}) == AdapterOptions()

    invalid_options: list[dict[str, object]] = [
        {"unknown": 1},
        {"dtype": "float16"},
        {"language_mode": "none"},
        {"processor_sampling_rate": 16_000},
    ]
    for raw in invalid_options:
        with pytest.raises(InvalidAdapterOptionsError):
            parse_adapter_options(raw)


@pytest.mark.parametrize(
    ("duration", "manifest", "request_options", "expected"),
    [
        (0.5, ManifestAdapterOptions(), AdapterOptions(), 39),
        (3.0, ManifestAdapterOptions(), AdapterOptions(), 70),
        (30.0, ManifestAdapterOptions(), AdapterOptions(), 407),
        (120.0, ManifestAdapterOptions(), AdapterOptions(), 1024),
        (3.0, ManifestAdapterOptions(max_new_tokens=77), AdapterOptions(), 77),
        (
            3.0,
            ManifestAdapterOptions(max_new_tokens=77),
            AdapterOptions(max_new_tokens=99),
            99,
        ),
        (
            1.0,
            ManifestAdapterOptions(max_new_tokens_per_second=20.0),
            AdapterOptions(),
            52,
        ),
        (
            1.0,
            ManifestAdapterOptions(max_new_tokens_per_second=20.0),
            AdapterOptions(max_new_tokens_per_second=10.0),
            42,
        ),
        (0.1, ManifestAdapterOptions(max_new_tokens_per_second=100.0), AdapterOptions(), 42),
    ],
)
def test_max_new_tokens_is_derived_from_duration_and_validated_overrides(
    duration: float,
    manifest: ManifestAdapterOptions,
    request_options: AdapterOptions,
    expected: int,
) -> None:
    assert derive_max_new_tokens(duration, manifest, request_options) == expected


@pytest.mark.parametrize("duration", [0.0, -1.0])
def test_max_new_tokens_rejects_non_positive_duration(duration: float) -> None:
    with pytest.raises(ValueError):
        derive_max_new_tokens(
            duration, ManifestAdapterOptions(), AdapterOptions()
        )


def test_transcript_text_normalization_strips_markers_and_collapses_whitespace() -> None:
    raw = (
        "  lang:ar  cafe\u0301\t<|im_start|> <asr_text>  ma\u0302ison  "
        "<|endoftext|>\n"
    )

    assert normalize_transcript_text(raw) == "caf\u00e9 m\u00e2ison"


def test_transcript_text_normalization_strips_multi_subtag_lang_prefix() -> None:
    assert normalize_transcript_text("lang:zh-Hans-CN 你好") == "你好"
    assert normalize_transcript_text("lang:ar lang:ar مرحبا") == "مرحبا"


def test_language_helpers_normalize_codes_and_aliases() -> None:
    assert normalize_language("Darija") == "ary"
    assert normalize_language("moroccan arabic") == "ary"
    assert normalize_language("AR") == "ar"
    assert normalize_language("pt_BR") == "pt-br"
    assert normalize_language_hint(None) is None
    assert normalize_language_hint("   ") is None
    assert normalize_language_hint(" Arabic ") == "ar"
    assert canonicalize_languages(["AR", "Arabic", "ary", "English"]) == [
        "ar",
        "ary",
        "en",
    ]

    for invalid in ["", "http://bad", "english!", "a"]:
        with pytest.raises(ValueError):
            normalize_language(invalid)
