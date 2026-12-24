"""Adapter option validation, language handling, and transcript cleanup."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from asr_worker_transformers5.errors import InvalidAdapterOptionsError
from asr_worker_transformers5.languages import canonicalize_languages, normalize_language

MAX_BATCH_SIZE = 128
MAX_MAX_NEW_TOKENS = 4096
MIN_DERIVED_MAX_NEW_TOKENS = 32
MAX_DERIVED_MAX_NEW_TOKENS = 1024
DEFAULT_MAX_NEW_TOKENS_PER_SECOND = 12.5
DEFAULT_MAX_NEW_TOKENS_OVERHEAD = 32
MAX_MAX_NEW_TOKENS_PER_SECOND = 100.0

SUPPORTED_DTYPES = ("bfloat16", "float16", "float32")
SUPPORTED_MODEL_TASKS = ("auto", "seq2seq", "ctc")
SUPPORTED_ATTN_IMPLEMENTATIONS = ("eager", "sdpa", "flash_attention_2")
SUPPORTED_LANGUAGE_MODES = ("prompt", "none")
SAMPLE_RATE = 16_000

ADAPTER_VOXTRAL_REALTIME = "voxtral-realtime"
ADAPTER_HF_GENERIC = "hf-generic"
KNOWN_ADAPTERS = (ADAPTER_VOXTRAL_REALTIME, ADAPTER_HF_GENERIC)

COMMON_MANIFEST_OPTION_KEYS = frozenset(
    {"batch_size", "max_new_tokens", "max_new_tokens_per_second"}
)
GENERIC_MANIFEST_OPTION_KEYS = COMMON_MANIFEST_OPTION_KEYS | {
    "dtype",
    "model_task",
    "model_attn_implementation",
    "processor_sampling_rate",
    "processor_padding",
    "language_mode",
    "default_language",
    "supported_languages",
    "trust_local_code",
}
REQUEST_OPTION_KEYS = COMMON_MANIFEST_OPTION_KEYS

_PROMPT_TOKEN_RE = re.compile(r"<\|[^|>]+\|>")
_LANG_PREFIX_RE = re.compile(
    r"^lang:[a-z]{2,3}(?:-[a-z0-9]{2,8})*\b", re.IGNORECASE
)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class ManifestAdapterOptions:
    """Validated adapter options declared in the manifest/config."""

    batch_size: int | None = None
    max_new_tokens: int | None = None
    max_new_tokens_per_second: float | None = None
    dtype: str = "bfloat16"
    model_task: str = "auto"
    model_attn_implementation: str | None = None
    processor_sampling_rate: int = SAMPLE_RATE
    processor_padding: bool = True
    language_mode: str = "prompt"
    default_language: str | None = None
    supported_languages: tuple[str, ...] = ()
    trust_local_code: bool = False


@dataclass(frozen=True)
class AdapterOptions:
    """Validated per-request adapter options."""

    batch_size: int | None = None
    max_new_tokens: int | None = None
    max_new_tokens_per_second: float | None = None


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _batch_size(value: Any) -> int:
    if not _is_int(value) or not 1 <= value <= MAX_BATCH_SIZE:
        raise InvalidAdapterOptionsError(
            "adapter option 'batch_size' must be an integer between 1 and "
            f"{MAX_BATCH_SIZE}."
        )
    return int(value)


def _max_new_tokens(value: Any) -> int:
    if not _is_int(value) or not 1 <= value <= MAX_MAX_NEW_TOKENS:
        raise InvalidAdapterOptionsError(
            "adapter option 'max_new_tokens' must be an integer between 1 and "
            f"{MAX_MAX_NEW_TOKENS}."
        )
    return int(value)


def _max_new_tokens_per_second(value: Any) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not 0 < float(value) <= MAX_MAX_NEW_TOKENS_PER_SECOND
    ):
        raise InvalidAdapterOptionsError(
            "adapter option 'max_new_tokens_per_second' must be a number "
            f"greater than 0 and at most {MAX_MAX_NEW_TOKENS_PER_SECOND:g}."
        )
    return float(value)


def _parse_common_manifest(
    raw: Mapping[str, Any],
    *,
    allowed_keys: frozenset[str],
) -> dict[str, Any]:
    unknown = sorted(set(raw) - allowed_keys)
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise InvalidAdapterOptionsError(f"Unsupported adapter option(s): {names}.")
    parsed: dict[str, Any] = {}
    if raw.get("batch_size") is not None:
        parsed["batch_size"] = _batch_size(raw["batch_size"])
    if raw.get("max_new_tokens") is not None:
        parsed["max_new_tokens"] = _max_new_tokens(raw["max_new_tokens"])
    if raw.get("max_new_tokens_per_second") is not None:
        parsed["max_new_tokens_per_second"] = _max_new_tokens_per_second(
            raw["max_new_tokens_per_second"]
        )
    return parsed


def parse_manifest_adapter_options(
    adapter: str, raw: Mapping[str, Any]
) -> ManifestAdapterOptions:
    """Validate manifest/startup adapter options for the selected adapter."""

    if adapter not in KNOWN_ADAPTERS:
        known = ", ".join(KNOWN_ADAPTERS)
        raise InvalidAdapterOptionsError(
            f"Unknown adapter {adapter!r}; known adapters: {known}."
        )
    allowed = (
        GENERIC_MANIFEST_OPTION_KEYS
        if adapter == ADAPTER_HF_GENERIC
        else COMMON_MANIFEST_OPTION_KEYS
    )
    common = _parse_common_manifest(raw, allowed_keys=allowed)
    if adapter != ADAPTER_HF_GENERIC:
        return ManifestAdapterOptions(**common)

    dtype = raw.get("dtype", "bfloat16")
    if not isinstance(dtype, str) or dtype not in SUPPORTED_DTYPES:
        known_dtypes = ", ".join(SUPPORTED_DTYPES)
        raise InvalidAdapterOptionsError(
            f"adapter option 'dtype' must be one of: {known_dtypes}."
        )

    model_task = raw.get("model_task", "auto")
    if not isinstance(model_task, str) or model_task not in SUPPORTED_MODEL_TASKS:
        known_tasks = ", ".join(SUPPORTED_MODEL_TASKS)
        raise InvalidAdapterOptionsError(
            f"adapter option 'model_task' must be one of: {known_tasks}."
        )

    attn = raw.get("model_attn_implementation")
    if attn is not None and (
        not isinstance(attn, str) or attn not in SUPPORTED_ATTN_IMPLEMENTATIONS
    ):
        known_attn = ", ".join(SUPPORTED_ATTN_IMPLEMENTATIONS)
        raise InvalidAdapterOptionsError(
            "adapter option 'model_attn_implementation' must be one of: "
            f"{known_attn}."
        )

    sampling_rate = raw.get("processor_sampling_rate", SAMPLE_RATE)
    if not _is_int(sampling_rate) or sampling_rate != SAMPLE_RATE:
        raise InvalidAdapterOptionsError(
            "adapter option 'processor_sampling_rate' must be "
            f"{SAMPLE_RATE} (normalized worker audio)."
        )

    padding = raw.get("processor_padding", True)
    if not isinstance(padding, bool):
        raise InvalidAdapterOptionsError(
            "adapter option 'processor_padding' must be a boolean."
        )

    language_mode = raw.get("language_mode", "prompt")
    if (
        not isinstance(language_mode, str)
        or language_mode not in SUPPORTED_LANGUAGE_MODES
    ):
        known_modes = ", ".join(SUPPORTED_LANGUAGE_MODES)
        raise InvalidAdapterOptionsError(
            f"adapter option 'language_mode' must be one of: {known_modes}."
        )

    raw_default_language = raw.get("default_language")
    default_language: str | None = None
    if raw_default_language is not None:
        if not isinstance(raw_default_language, str) or not raw_default_language.strip():
            raise InvalidAdapterOptionsError(
                "adapter option 'default_language' must be a non-empty language code."
            )
        try:
            default_language = normalize_language(raw_default_language)
        except ValueError as exc:
            raise InvalidAdapterOptionsError(
                f"adapter option 'default_language' is invalid: {exc}."
            ) from None
        if language_mode == "none":
            raise InvalidAdapterOptionsError(
                "adapter option 'default_language' cannot be used when "
                "language_mode is 'none'."
            )

    raw_supported = raw.get("supported_languages", [])
    if not isinstance(raw_supported, (list, tuple)):
        raise InvalidAdapterOptionsError(
            "adapter option 'supported_languages' must be a list of language codes."
        )
    supported_list: list[str] = []
    for index, item in enumerate(raw_supported):
        if not isinstance(item, str) or not item.strip():
            raise InvalidAdapterOptionsError(
                "adapter option 'supported_languages' must contain non-empty "
                f"language codes (invalid item at index {index})."
            )
    try:
        supported_list = canonicalize_languages(
            [item for item in raw_supported if isinstance(item, str)]
        )
    except ValueError as exc:
        raise InvalidAdapterOptionsError(
            f"adapter option 'supported_languages' is invalid: {exc}."
        ) from None
    supported_languages = tuple(supported_list)
    if (
        default_language is not None
        and supported_languages
        and default_language not in supported_languages
    ):
        raise InvalidAdapterOptionsError(
            f"adapter option 'default_language' ({default_language!r}) must be "
            "included in 'supported_languages'."
        )

    trust_local_code = raw.get("trust_local_code", False)
    if not isinstance(trust_local_code, bool):
        raise InvalidAdapterOptionsError(
            "adapter option 'trust_local_code' must be a boolean."
        )

    return ManifestAdapterOptions(
        **common,
        dtype=dtype,
        model_task=model_task,
        model_attn_implementation=attn,
        processor_sampling_rate=int(sampling_rate),
        processor_padding=padding,
        language_mode=language_mode,
        default_language=default_language,
        supported_languages=supported_languages,
        trust_local_code=trust_local_code,
    )


def parse_adapter_options(raw: Mapping[str, Any]) -> AdapterOptions:
    """Validate per-request adapter_options."""

    unknown = sorted(set(raw) - REQUEST_OPTION_KEYS)
    if unknown:
        names = ", ".join(repr(name) for name in unknown)
        raise InvalidAdapterOptionsError(f"Unsupported adapter option(s): {names}.")
    parsed = _parse_common_manifest(raw, allowed_keys=REQUEST_OPTION_KEYS)
    return AdapterOptions(
        batch_size=parsed.get("batch_size"),
        max_new_tokens=parsed.get("max_new_tokens"),
        max_new_tokens_per_second=parsed.get("max_new_tokens_per_second"),
    )


def derive_max_new_tokens(
    duration_seconds: float,
    manifest_options: ManifestAdapterOptions,
    request_options: AdapterOptions,
) -> int:
    """Derive a bounded generation budget from chunk duration and options."""

    if duration_seconds <= 0:
        raise ValueError("chunk duration must be positive")
    if request_options.max_new_tokens is not None:
        return request_options.max_new_tokens
    if manifest_options.max_new_tokens is not None:
        return manifest_options.max_new_tokens
    per_second = (
        request_options.max_new_tokens_per_second
        if request_options.max_new_tokens_per_second is not None
        else manifest_options.max_new_tokens_per_second
    )
    if per_second is None:
        per_second = DEFAULT_MAX_NEW_TOKENS_PER_SECOND
    estimate = (
        math.ceil(duration_seconds * per_second) + DEFAULT_MAX_NEW_TOKENS_OVERHEAD
    )
    return max(
        MIN_DERIVED_MAX_NEW_TOKENS,
        min(MAX_DERIVED_MAX_NEW_TOKENS, estimate),
    )


def normalize_transcript_text(text: str) -> str:
    """Deterministically clean transcript text: NFC, markers, whitespace."""

    normalized = unicodedata.normalize("NFC", text)
    normalized = _PROMPT_TOKEN_RE.sub(" ", normalized)
    normalized = normalized.replace("<asr_text>", " ")
    normalized = normalized.strip()
    match = _LANG_PREFIX_RE.match(normalized)
    while match is not None:
        normalized = normalized[match.end() :].strip()
        match = _LANG_PREFIX_RE.match(normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized)
    return normalized.strip()


__all__ = [
    "ADAPTER_HF_GENERIC",
    "ADAPTER_VOXTRAL_REALTIME",
    "AdapterOptions",
    "COMMON_MANIFEST_OPTION_KEYS",
    "DEFAULT_MAX_NEW_TOKENS_OVERHEAD",
    "DEFAULT_MAX_NEW_TOKENS_PER_SECOND",
    "GENERIC_MANIFEST_OPTION_KEYS",
    "KNOWN_ADAPTERS",
    "MAX_BATCH_SIZE",
    "MAX_DERIVED_MAX_NEW_TOKENS",
    "MAX_MAX_NEW_TOKENS",
    "MAX_MAX_NEW_TOKENS_PER_SECOND",
    "MIN_DERIVED_MAX_NEW_TOKENS",
    "ManifestAdapterOptions",
    "REQUEST_OPTION_KEYS",
    "SAMPLE_RATE",
    "SUPPORTED_ATTN_IMPLEMENTATIONS",
    "SUPPORTED_DTYPES",
    "SUPPORTED_LANGUAGE_MODES",
    "SUPPORTED_MODEL_TASKS",
    "derive_max_new_tokens",
    "normalize_transcript_text",
    "parse_adapter_options",
    "parse_manifest_adapter_options",
]
