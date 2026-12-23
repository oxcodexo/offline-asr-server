"""Model-aware request validation shared by transcription entry points."""

from __future__ import annotations

import json
from typing import Any, cast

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


def validate_language_hint(model: ModelEntry, raw_hint: str | None) -> str | None:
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
    if model.languages and hint not in model.languages:
        supported = ", ".join(model.languages)
        raise ApiError(
            422,
            f"Language {hint!r} is not supported by model {model.id!r}. "
            f"Declared languages: {supported}.",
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
) -> None:
    granularities = [
        item.strip().lower()
        for item in timestamp_granularities
        if item and item.strip()
    ]
    unsupported = [item for item in granularities if item != "segment"]
    if unsupported:
        requested = ", ".join(sorted(set(unsupported)))
        raise ApiError(
            422,
            f"Unsupported timestamp granularity: {requested}. "
            "Only segment-level timestamps are supported.",
            code="unsupported_capability",
            param="timestamp_granularities[]",
        )
    if "segment" in granularities and not model.capabilities.get("segments", False):
        raise ApiError(
            422,
            f"Model {model.id!r} does not support segment timestamps.",
            code="unsupported_capability",
            param="timestamp_granularities[]",
        )
    if diarization or diarize:
        raise ApiError(
            422,
            "Diarization is not supported.",
            code="unsupported_capability",
            param="diarization",
        )

    requested_task = task.strip().lower() or "transcribe"
    if requested_task != "transcribe" or translation:
        label = requested_task if requested_task != "transcribe" else "translate"
        raise ApiError(
            422,
            f"Task {label!r} is not supported. Only 'transcribe' is supported.",
            code="unsupported_capability",
            param="task",
        )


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
