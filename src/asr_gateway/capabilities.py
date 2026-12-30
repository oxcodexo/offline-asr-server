"""Authoritative capability vocabulary shared by manifests, workers, and gateway.

This module intentionally depends only on the Python standard library so the
manifest validator can be copied into the offline preflight bundle.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from asr_gateway.languages import canonicalize_languages, normalize_language

CAPABILITY_SCHEMA_VERSION = "1.0"

BOOLEAN_CAPABILITIES: tuple[str, ...] = (
    "segments",
    "word_timestamps",
    "diarization",
    "translation",
    "language_detection",
    "prompt_support",
    "streaming",
    "alignment",
    "refinement",
    "vocal_isolation",
    "dictation_readiness",
)
LIST_CAPABILITIES: tuple[str, ...] = ("speech_translation_targets",)
CAPABILITY_NAMES: tuple[str, ...] = BOOLEAN_CAPABILITIES + LIST_CAPABILITIES
ALLOWED_CAPABILITIES: frozenset[str] = frozenset(CAPABILITY_NAMES)

_DEFAULT_BOOLEAN_VALUES: dict[str, bool] = {
    "segments": True,
    "word_timestamps": False,
    "diarization": False,
    "translation": False,
    "language_detection": False,
    "prompt_support": False,
    "streaming": False,
    "alignment": False,
    "refinement": False,
    "vocal_isolation": False,
    "dictation_readiness": False,
}


class CapabilityViolation(Exception):
    """A request asks for something a model cannot provide."""

    def __init__(self, message: str, *, code: str, param: str) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.param = param


def default_capabilities() -> dict[str, Any]:
    """Return a fresh canonical capability map with conservative defaults."""

    capabilities: dict[str, Any] = dict(_DEFAULT_BOOLEAN_VALUES)
    capabilities.update({"speech_translation_targets": []})
    return capabilities


DEFAULT_CAPABILITIES: dict[str, Any] = default_capabilities()


def _normalize_targets(value: Any, *, key: str) -> list[str]:
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"capability {key!r} must be a list of language codes")
    targets: list[str] = []
    for item in value:
        if not isinstance(item, str):
            raise ValueError(f"capability {key!r} must be a list of language codes")
        try:
            code = normalize_language(item)
        except ValueError as exc:
            raise ValueError(f"capability {key!r} is invalid: {exc}") from None
        if code not in targets:
            targets.append(code)
    return targets


def normalize_capabilities(raw: Mapping[str, Any] | None) -> dict[str, Any]:
    """Validate and normalize a capability declaration, filling defaults.

    Unknown names, invalid value shapes, and contradictory declarations are
    rejected with ``ValueError``.
    """

    if raw is None:
        raw = {}
    if not isinstance(raw, Mapping):
        raise ValueError("capabilities must be a table")
    unknown = sorted(set(raw) - ALLOWED_CAPABILITIES)
    if unknown:
        known = ", ".join(sorted(ALLOWED_CAPABILITIES))
        names = ", ".join(repr(name) for name in unknown)
        raise ValueError(f"unknown capability {names}; known capabilities: {known}")

    normalized = default_capabilities()
    for key in BOOLEAN_CAPABILITIES:
        if key not in raw:
            continue
        value = raw[key]
        if not isinstance(value, bool):
            raise ValueError(f"capability {key!r} must be a boolean")
        normalized[key] = value
    if "speech_translation_targets" in raw:
        normalized["speech_translation_targets"] = _normalize_targets(
            raw["speech_translation_targets"],
            key="speech_translation_targets",
        )

    _validate_contradictions(normalized)
    return normalized


def _validate_contradictions(capabilities: Mapping[str, Any]) -> None:
    if not capabilities["segments"]:
        for dependent in ("word_timestamps", "diarization"):
            if capabilities[dependent]:
                raise ValueError(
                    f"contradictory capability declaration: {dependent!r} requires "
                    "'segments = true'"
                )
    targets = capabilities["speech_translation_targets"]
    if targets and not capabilities["translation"]:
        raise ValueError(
            "contradictory capability declaration: speech_translation_targets "
            "requires 'translation = true'"
        )
    if capabilities["translation"] and not targets:
        raise ValueError(
            "contradictory capability declaration: 'translation = true' requires "
            "at least one speech translation target"
        )


def aggregate_capabilities(
    manifest_capabilities: Mapping[str, Any],
    worker_capabilities: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Intersect manifest declarations with live worker capability reports."""

    declared = normalize_capabilities(manifest_capabilities)
    if worker_capabilities is None:
        return declared
    reported = normalize_capabilities(worker_capabilities)
    aggregated = default_capabilities()
    for key in BOOLEAN_CAPABILITIES:
        aggregated[key] = bool(declared[key] and reported[key])
    declared_targets = declared["speech_translation_targets"]
    reported_targets = set(reported["speech_translation_targets"])
    aggregated["speech_translation_targets"] = [
        target for target in declared_targets if target in reported_targets
    ]
    if not aggregated["speech_translation_targets"]:
        aggregated["translation"] = False
    if not aggregated["segments"]:
        aggregated["word_timestamps"] = False
        aggregated["diarization"] = False
    return aggregated


def aggregate_languages(
    declared: Iterable[str] | None,
    reported: Iterable[str] | None,
) -> list[str]:
    """Return declared languages narrowed by a non-empty worker report."""

    declared_list = canonicalize_languages(declared or [])
    reported_list = canonicalize_languages(reported or [])
    if not reported_list:
        return declared_list
    reported_set = set(reported_list)
    if not declared_list:
        return reported_list
    narrowed = [code for code in declared_list if code in reported_set]
    # ``ary`` is a regional Arabic variant accepted whenever generic Arabic is
    # declared, but only narrow when the worker explicitly reports neither.
    if declared_list == ["ar"] and "ary" in reported_set:
        return declared_list
    return narrowed


def logical_language_supported(languages: Sequence[str], requested: str) -> bool:
    if not languages or requested in languages:
        return True
    return requested == "ary" and "ar" in languages


def tasks_for_capabilities(capabilities: Mapping[str, Any]) -> list[str]:
    tasks = ["transcribe"]
    if capabilities.get("translation", False):
        tasks.append("translate")
    return tasks


def _unsupported(model_label: str, feature: str, *, param: str) -> CapabilityViolation:
    return CapabilityViolation(
        f"Model {model_label!r} does not support {feature}.",
        code="unsupported_capability",
        param=param,
    )


def check_requested_capabilities(
    capabilities: Mapping[str, Any],
    *,
    model_label: str = "the selected model",
    supported_languages: Sequence[str] = (),
    timestamp_granularities: Sequence[str] = (),
    diarization: bool = False,
    diarize: bool = False,
    task: str = "transcribe",
    translation: bool = False,
    prompt: str | None = None,
    stream: bool = False,
    target_language: str | None = None,
    alignment: bool = False,
    refinement: bool = False,
    vocal_isolation: bool = False,
    dictation: bool = False,
    language_detection: bool = False,
    source_language: str | None = None,
) -> None:
    """Validate every requested feature against a normalized capability map.

    This is the single gate shared by sync, jobs, streaming, and admin code.
    """

    normalized = normalize_capabilities(capabilities)

    granularities = [
        item.strip().lower()
        for item in timestamp_granularities
        if item and item.strip()
    ]
    unsupported = [item for item in granularities if item not in {"segment", "word"}]
    if unsupported:
        requested = ", ".join(sorted(set(unsupported)))
        raise CapabilityViolation(
            f"Unsupported timestamp granularity: {requested}. "
            "Supported granularities: segment, word.",
            code="unsupported_capability",
            param="timestamp_granularities[]",
        )
    if "segment" in granularities and not normalized["segments"]:
        raise CapabilityViolation(
            f"Model {model_label!r} does not support segment timestamps.",
            code="unsupported_capability",
            param="timestamp_granularities[]",
        )
    if "word" in granularities and not normalized["word_timestamps"]:
        raise CapabilityViolation(
            f"Model {model_label!r} does not support word timestamps.",
            code="unsupported_capability",
            param="timestamp_granularities[]",
        )

    if (diarization or diarize) and not normalized["diarization"]:
        raise _unsupported(model_label, "diarization", param="diarization")

    requested_task = task.strip().lower() or "transcribe"
    if requested_task not in {"transcribe", "translate"}:
        raise CapabilityViolation(
            f"Task {requested_task!r} is not supported. Supported tasks: transcribe, translate.",
            code="unsupported_capability",
            param="task",
        )
    translate_requested = requested_task == "translate" or translation
    if translate_requested:
        if not normalized["translation"]:
            param = "task" if requested_task != "transcribe" else "translation"
            raise _unsupported(model_label, "translation", param=param)
        raw_target = (
            target_language if target_language and target_language.strip() else "en"
        )
        try:
            target = normalize_language(raw_target)
        except ValueError as exc:
            raise CapabilityViolation(
                f"Invalid target_language: {exc}.",
                code="invalid_language",
                param="target_language",
            ) from None
        targets = normalized["speech_translation_targets"]
        if target not in targets:
            supported = ", ".join(targets)
            raise CapabilityViolation(
                f"Target language {target!r} is not supported by model "
                f"{model_label!r}. Supported targets: {supported}.",
                code="unsupported_translation_target",
                param="target_language",
            )
        if source_language is not None:
            if source_language == target:
                raise CapabilityViolation(
                    f"Target language {target!r} must differ from the source "
                    "language for translation.",
                    code="invalid_translation_target",
                    param="target_language",
                )
            if not logical_language_supported(supported_languages, source_language):
                raise CapabilityViolation(
                    f"Language {source_language!r} is not supported by model "
                    f"{model_label!r} for translation.",
                    code="unsupported_language",
                    param="language",
                )

    if prompt is not None and prompt.strip() and not normalized["prompt_support"]:
        raise _unsupported(model_label, "prompt hints", param="prompt")
    if stream and not normalized["streaming"]:
        raise _unsupported(model_label, "streaming", param="stream")
    if alignment and not normalized["alignment"]:
        raise _unsupported(model_label, "alignment", param="alignment")
    if refinement and not normalized["refinement"]:
        raise _unsupported(model_label, "refinement", param="refinement")
    if vocal_isolation and not normalized["vocal_isolation"]:
        raise _unsupported(model_label, "vocal isolation", param="vocal_isolation")
    if dictation and not normalized["dictation_readiness"]:
        raise _unsupported(model_label, "dictation readiness", param="dictation")
    if language_detection and not normalized["language_detection"]:
        raise _unsupported(
            model_label, "language detection", param="language_detection"
        )


__all__ = [
    "ALLOWED_CAPABILITIES",
    "BOOLEAN_CAPABILITIES",
    "CAPABILITY_NAMES",
    "CAPABILITY_SCHEMA_VERSION",
    "CapabilityViolation",
    "DEFAULT_CAPABILITIES",
    "LIST_CAPABILITIES",
    "aggregate_capabilities",
    "aggregate_languages",
    "check_requested_capabilities",
    "default_capabilities",
    "logical_language_supported",
    "normalize_capabilities",
    "tasks_for_capabilities",
]
