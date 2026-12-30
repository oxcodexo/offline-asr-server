"""Versioned capability discovery generated from live catalogue and worker state."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from fastapi import Request

from asr_gateway.capabilities import (
    BOOLEAN_CAPABILITIES,
    CAPABILITY_SCHEMA_VERSION,
    tasks_for_capabilities,
)
from asr_gateway.capability_state import EffectiveModelCapabilities
from asr_gateway.manifest import ModelEntry
from asr_gateway.request_context import (
    get_capability_resolver,
    get_registry,
    get_settings,
)

API_VERSION = "v1"
INPUT_FORMATS = ["wav", "mp3", "m4a", "ogg", "opus", "webm", "flac"]
EVENTS: list[str] = []
CONTROL_MESSAGES: list[str] = []


def _endpoint(method: str, path: str, summary: str, *, auth: str) -> dict[str, str]:
    return {
        "method": method,
        "path": path,
        "summary": summary,
        "auth": auth,
    }


def _endpoints() -> list[dict[str, str]]:
    bearer = "Bearer API key"
    return [
        _endpoint(
            "GET", "/v1/models", "List models available to the caller", auth=bearer
        ),
        _endpoint(
            "POST",
            "/v1/audio/transcriptions",
            "Synchronous transcription",
            auth=bearer,
        ),
        _endpoint(
            "POST", "/v1/jobs", "Create a durable transcription job", auth=bearer
        ),
        _endpoint("GET", "/v1/jobs", "List durable transcription jobs", auth=bearer),
        _endpoint(
            "GET",
            "/v1/jobs/{job_id}",
            "Fetch one durable transcription job",
            auth=bearer,
        ),
        _endpoint(
            "POST",
            "/v1/jobs/{job_id}/cancel",
            "Cancel a durable transcription job",
            auth=bearer,
        ),
        _endpoint(
            "DELETE",
            "/v1/jobs/{job_id}",
            "Delete a durable transcription job",
            auth=bearer,
        ),
        _endpoint(
            "GET",
            "/v1/capabilities",
            "Discover live capabilities for the caller",
            auth=bearer,
        ),
    ]


def _model_payload(
    model: ModelEntry, effective: EffectiveModelCapabilities
) -> dict[str, Any]:
    return {
        "id": model.id,
        "object": "model",
        "aliases": list(model.aliases),
        "adapter": model.adapter,
        "languages": list(effective.languages),
        "capabilities": dict(effective.capabilities),
        "tasks": tasks_for_capabilities(effective.capabilities),
        "worker_reported": effective.worker_reported,
    }


def _aggregate_features(
    effects: Sequence[EffectiveModelCapabilities],
) -> dict[str, Any]:
    features: dict[str, Any] = {name: False for name in BOOLEAN_CAPABILITIES}
    features["speech_translation_targets"] = []
    targets: list[str] = []
    for effect in effects:
        capabilities = effect.capabilities
        for name in BOOLEAN_CAPABILITIES:
            if bool(capabilities.get(name, False)):
                features[name] = True
        if capabilities.get("translation", False):
            raw_targets = capabilities.get("speech_translation_targets", [])
            if isinstance(raw_targets, list):
                for target in raw_targets:
                    if isinstance(target, str) and target not in targets:
                        targets.append(target)
    features["speech_translation_targets"] = targets
    return features


async def build_discovery(
    request: Request, *, models: Sequence[ModelEntry] | None = None
) -> dict[str, Any]:
    selected = (
        list(get_registry(request).enabled_models) if models is None else list(models)
    )
    resolver = get_capability_resolver(request)
    resolved = await resolver.resolve_many(selected)
    ordered_effects = [resolved[model.id] for model in selected]
    model_entries = [_model_payload(model, resolved[model.id]) for model in selected]
    settings = get_settings(request)
    limits = settings.gateway.limits
    features = _aggregate_features(ordered_effects)
    clock = getattr(request.app.state, "clock", None)
    generated_at = float(clock()) if callable(clock) else 0.0
    return {
        "object": "discovery",
        "schema_version": CAPABILITY_SCHEMA_VERSION,
        "api_version": API_VERSION,
        "generated_at": generated_at,
        "endpoints": _endpoints(),
        "input_formats": list(INPUT_FORMATS),
        "events": list(EVENTS),
        "control_messages": list(CONTROL_MESSAGES),
        "streaming": {
            "supported": False,
            "events": list(EVENTS),
            "control_messages": list(CONTROL_MESSAGES),
        },
        "features": features,
        "limits": {
            "max_upload_bytes": limits.max_upload_bytes,
            "max_duration_seconds": limits.max_duration_seconds,
            "sync_max_duration_seconds": limits.sync_max_duration_seconds,
            "sync_max_wait_seconds": limits.sync_max_wait_seconds,
            "max_base64_bytes": limits.max_base64_bytes,
            "max_queued_jobs_per_model": settings.gateway.jobs.max_queued_jobs_per_model,
        },
        "models": model_entries,
    }


__all__ = ["API_VERSION", "INPUT_FORMATS", "build_discovery"]
