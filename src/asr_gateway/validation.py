"""Model-aware request validation shared by transcription entry points."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import Any, cast

from asr_gateway.capabilities import (
    CapabilityViolation,
    check_requested_capabilities,
)
from asr_gateway.config import ApiPrincipal
from asr_gateway.errors import ApiError
from asr_gateway.languages import normalize_language_hint
from asr_gateway.manifest import ModelEntry, ModelRegistry


def resolve_model_reference(
    registry: ModelRegistry, model_reference: str
) -> ModelEntry:
    reference = model_reference.strip()
    if not reference:
        raise ApiError(
            422,
            "The model field must not be empty.",
            code="invalid_model",
            param="model",
        )
    resolved_model = registry.resolve(reference)
    if resolved_model is None:
        raise ApiError(
            404,
            f"The model {reference!r} does not exist or is not enabled.",
            code="model_not_found",
            param="model",
        )
    return resolved_model


def ensure_model_allowed(principal: ApiPrincipal, model: ModelEntry) -> None:
    if not principal.allows_model(model.id, model.aliases):
        raise ApiError(
            403,
            f"This API key is not allowed to use model {model.id!r}.",
            code="model_not_allowed",
            param="model",
        )


def validate_language_hint(
    model: ModelEntry,
    raw_hint: str | None,
    *,
    languages: Sequence[str] | None = None,
    languages_restricted: bool | None = None,
) -> str | None:
    try:
        hint = normalize_language_hint(raw_hint)
    except ValueError as exc:
        raise ApiError(
            422,
            f"Invalid language hint: {exc}.",
            code="invalid_language",
            param="language",
        ) from None

    if hint is None:
        return None
    supported_languages = list(model.languages if languages is None else languages)
    restricted = (
        bool(supported_languages)
        if languages_restricted is None
        else languages_restricted
    )
    supported = bool(supported_languages) and (
        hint in supported_languages or (hint == "ary" and "ar" in supported_languages)
    )
    if restricted and not supported:
        rendered = ", ".join(supported_languages)
        raise ApiError(
            422,
            f"Language {hint!r} is not supported by model {model.id!r}. "
            f"Declared languages: {rendered}.",
            code="unsupported_language",
            param="language",
        )
    return hint


def validate_requested_capabilities(
    model: ModelEntry,
    *,
    timestamp_granularities: list[str],
    diarization: bool,
    diarize: bool,
    task: str,
    translation: bool,
    prompt: str | None = None,
    stream: bool = False,
    target_language: str | None = None,
    alignment: bool = False,
    refinement: bool = False,
    vocal_isolation: bool = False,
    dictation: bool = False,
    language_detection: bool = False,
    language: str | None = None,
    capabilities: Mapping[str, Any] | None = None,
    languages: Sequence[str] | None = None,
) -> None:
    capability_map = model.capabilities if capabilities is None else capabilities
    supported_languages = model.languages if languages is None else languages
    try:
        check_requested_capabilities(
            capability_map,
            model_label=model.id,
            supported_languages=supported_languages,
            timestamp_granularities=timestamp_granularities,
            diarization=diarization,
            diarize=diarize,
            task=task,
            translation=translation,
            prompt=prompt,
            stream=stream,
            target_language=target_language,
            alignment=alignment,
            refinement=refinement,
            vocal_isolation=vocal_isolation,
            dictation=dictation,
            language_detection=language_detection,
            source_language=language,
        )
    except CapabilityViolation as exc:
        raise ApiError(422, exc.message, code=exc.code, param=exc.param) from None


def parse_adapter_options(raw: str | None) -> dict[str, Any]:
    if raw is None or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        raise _invalid_adapter_options() from None
    if not isinstance(parsed, dict):
        raise _invalid_adapter_options()
    return cast(dict[str, Any], parsed)


def parse_adapter_options_value(raw: object) -> dict[str, Any]:
    if raw is None:
        return {}
    if isinstance(raw, str):
        return parse_adapter_options(raw)
    if isinstance(raw, dict):
        return cast(dict[str, Any], raw)
    raise _invalid_adapter_options()


def _invalid_adapter_options() -> ApiError:
    return ApiError(
        422,
        "adapter_options must be a JSON object.",
        code="invalid_adapter_options",
        param="adapter_options",
    )
