"""Admin-facing API reference data.

The catalog is data-only: it describes the live HTTP contract and includes
copyable curl examples, but it never executes requests.
"""

from __future__ import annotations

from typing import Any


def _endpoint(
    method: str,
    path: str,
    summary: str,
    *,
    auth: str,
    description: str = "",
    request: dict[str, Any] | None = None,
    curl: str | None = None,
    notes: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "method": method,
        "path": path,
        "summary": summary,
        "auth": auth,
        "description": description,
        "request": request,
        "curl": curl,
        "notes": notes or [],
    }


def build_api_catalog(
    *,
    base_url: str,
    model_data: list[dict[str, Any]],
    key_count: int,
    admin_auth: str = "bearer admin key",
    public_docs_enabled: bool = False,
) -> dict[str, Any]:
    """Return the structured API reference for the admin API and UI."""

    asr = "$ASR_API_KEY"
    admin = "$ASR_ADMIN_KEY"
    public = [
        _endpoint(
            "GET",
            "/v1/models",
            "List models available to the caller",
            auth="Bearer API key",
            description=(
                "Returns enabled models filtered by the caller key's allowed "
                "model list. An empty allowlist exposes no models."
            ),
            curl=f'curl -sS -H "Authorization: Bearer {asr}" "$BASE_URL/v1/models"',
            notes=[
                "Disabled models are never listed.",
                "Each entry includes aliases, canonical languages, tasks, and live capabilities.",
            ],
        ),
        _endpoint(
            "GET",
            "/.well-known/asr-capabilities",
            "Public capability discovery",
            auth="none",
            description=(
                "Unauthenticated versioned discovery document generated from the "
                "live catalogue and reachable worker capability reports."
            ),
            curl='curl -sS "$BASE_URL/.well-known/asr-capabilities"',
        ),
        _endpoint(
            "GET",
            "/v1/capabilities",
            "Discover live capabilities for the caller",
            auth="Bearer API key",
            description=(
                "Versioned discovery document generated from the live model "
                "catalogue and reachable worker capability reports."
            ),
            curl=f'curl -sS -H "Authorization: Bearer {asr}" "$BASE_URL/v1/capabilities"',
            notes=[
                "Includes supported endpoints, input formats, features, limits, and models.",
                "Matches the public /.well-known/asr-capabilities schema.",
            ],
        ),
        _endpoint(
            "POST",
            "/v1/audio/transcriptions",
            "Synchronous transcription",
            auth="Bearer API key",
            description=(
                "Upload audio and receive a transcription in json, text, "
                "verbose_json, srt, or vtt format."
            ),
            request={
                "content_type": "multipart/form-data",
                "fields": {
                    "file": "audio file (required)",
                    "model": "model ID or alias (required)",
                    "language": "optional language hint",
                    "prompt": "optional prompt hint (requires prompt_support capability)",
                    "temperature": "optional finite number in 0..1",
                    "response_format": "json | text | verbose_json | srt | vtt",
                    "timestamp_granularities[]": "segment | word",
                    "diarization": "boolean (capability-gated)",
                    "task": "transcribe | translate",
                    "target_language": "translation target language",
                    "stream": (
                        "boolean (HTTP batch route rejects true with "
                        "unsupported_streaming pointing to the WebSocket endpoint)"
                    ),
                    "alignment": "boolean (capability-gated)",
                    "refinement": "boolean (capability-gated)",
                    "vocal_isolation": "boolean (capability-gated)",
                    "dictation": "boolean (capability-gated)",
                    "language_detection": "boolean (capability-gated)",
                    "adapter_options": "JSON object string",
                },
            },
            curl=(
                f'curl -sS -H "Authorization: Bearer {asr}" '
                '-F "model=fihria-asr-1.7b" -F "file=@sample.wav" '
                '"$BASE_URL/v1/audio/transcriptions"'
            ),
            notes=[
                "Limits: max_upload_bytes, sync_max_duration_seconds, sync_max_wait_seconds.",
                "Per-key rate limit defaults to 60 requests/minute.",
                (
                    "verbose_json includes task, language, duration, text, and "
                    "segments with standard metadata; SRT/VTT are rendered "
                    "server-side."
                ),
                (
                    "HTTP stream=true returns 422 unsupported_streaming pointing to "
                    "the WebSocket streaming endpoint /v1/audio/stream."
                ),
            ],
        ),
        _endpoint(
            "GET",
            "/v1/audio/stream",
            "WebSocket streaming transcription",
            auth="Bearer API key",
            description=(
                "Versioned WebSocket endpoint accepting raw 16 kHz mono PCM or "
                "containerized audio. Gateway VAD commits utterances through the "
                "normal scheduler and worker contract in pseudo_streaming mode."
            ),
            request={
                "protocol": "websocket",
                "query": {
                    "model": "model ID or alias (required)",
                    "input_format": "pcm_s16le | auto | wav | mp3 | m4a | ogg | opus | webm | flac",
                    "sample_rate": "16000",
                    "channels": "1",
                    "language": "optional language hint",
                    "adapter_options": "JSON object string",
                    "api_key": "API key alternative to Authorization header",
                },
                "binary": "raw PCM s16le frames or buffered container audio",
                "control_json": {
                    "type": "end | pause | resume | cancel"
                },
            },
            notes=[
                "Events: session.status, partial, final, utterance.summary, and error "
                "with stable session/event IDs.",
                "Batch-only models emit pseudo-streaming partials immediately before "
                "each final.",
                "Limits cover frame/message size, session duration, concurrency, "
                "pending utterances, buffered bytes, and slow consumers.",
                "See docs/streaming.md for protocol, close codes, and error payloads.",
            ],
        ),
        _endpoint(
            "GET",
            "/v1/requests",
            "List tracked synchronous requests",
            auth="Bearer API key",
            description=(
                "Lists bounded status metadata for the caller key's recent "
                "synchronous transcription requests. Transcript bodies are never stored."
            ),
            curl=f'curl -sS -H "Authorization: Bearer {asr}" "$BASE_URL/v1/requests"',
        ),
        _endpoint(
            "GET",
            "/v1/requests/{request_id}",
            "Fetch one tracked synchronous request",
            auth="Bearer API key",
            description=(
                "Only the owning API key can inspect the request. Reports "
                "cancel_requested and work_may_continue semantics."
            ),
            curl=(
                f'curl -sS -H "Authorization: Bearer {asr}" '
                '"$BASE_URL/v1/requests/REQUEST_ID"'
            ),
        ),
        _endpoint(
            "POST",
            "/v1/requests/{request_id}/cancel",
            "Cancel an owned synchronous request",
            auth="Bearer API key",
            description=(
                "Queued requests are cancelled before dispatch. In-flight worker "
                "calls cannot be force-stopped and report work_may_continue."
            ),
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {asr}" '
                '"$BASE_URL/v1/requests/REQUEST_ID/cancel"'
            ),
        ),
        _endpoint(
            "POST",
            "/v1/jobs",
            "Create an asynchronous transcription job",
            auth="Bearer API key",
            description=(
                "Submit audio as multipart file, base64, or allowlisted URL. "
                "Jobs are owned by the stable API key ID."
            ),
            request={
                "content_type": "multipart/form-data or application/json",
                "fields": {
                    "model": "model ID or alias (required)",
                    "file": "audio file (multipart)",
                    "audio_base64": "base64 audio (JSON)",
                    "audio_url": "allowlisted URL (JSON)",
                    "language": "optional language hint",
                    "prompt": "optional prompt hint (requires prompt_support capability)",
                    "temperature": "optional finite number in 0..1",
                    "response_format": "json | text | verbose_json | srt | vtt",
                    "timestamp_granularities[]": "segment | word",
                    "diarization": "boolean (capability-gated)",
                    "task": "transcribe | translate",
                    "target_language": "translation target language",
                    "stream": (
                        "boolean (HTTP batch route rejects true with "
                        "unsupported_streaming pointing to the WebSocket endpoint)"
                    ),
                    "alignment": "boolean (capability-gated)",
                    "refinement": "boolean (capability-gated)",
                    "vocal_isolation": "boolean (capability-gated)",
                    "dictation": "boolean (capability-gated)",
                    "language_detection": "boolean (capability-gated)",
                    "adapter_options": "JSON object string",
                },
            },
            curl=(
                f'curl -sS -H "Authorization: Bearer {asr}" '
                '-F "model=fihria-asr-1.7b" -F "file=@sample.wav" '
                '"$BASE_URL/v1/jobs"'
            ),
            notes=[
                "Returns 202 with a job object.",
                (
                    "Accepts the same option set as synchronous transcription; "
                    "results include task, language, duration, text, and segments "
                    "with standard metadata."
                ),
                (
                    "HTTP stream=true returns 422 unsupported_streaming pointing to "
                    "the WebSocket streaming endpoint /v1/audio/stream."
                ),
            ],
        ),
        _endpoint(
            "GET",
            "/v1/jobs",
            "List jobs owned by the caller key",
            auth="Bearer API key",
            description="Filter by status and model; paginated with limit/offset.",
            curl=f'curl -sS -H "Authorization: Bearer {asr}" "$BASE_URL/v1/jobs"',
        ),
        _endpoint(
            "GET",
            "/v1/jobs/{job_id}",
            "Fetch one job",
            auth="Bearer API key",
            description="Only the owning API key can fetch the job.",
            curl=(
                f'curl -sS -H "Authorization: Bearer {asr}" "$BASE_URL/v1/jobs/JOB_ID"'
            ),
        ),
        _endpoint(
            "POST",
            "/v1/jobs/{job_id}/cancel",
            "Request cancellation of an owned job",
            auth="Bearer API key",
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {asr}" '
                '"$BASE_URL/v1/jobs/JOB_ID/cancel"'
            ),
        ),
        _endpoint(
            "DELETE",
            "/v1/jobs/{job_id}",
            "Delete an owned job",
            auth="Bearer API key",
            description="Aborts active work and removes stored job metadata.",
            curl=(
                f'curl -sS -X DELETE -H "Authorization: Bearer {asr}" "$BASE_URL/v1/jobs/JOB_ID"'
            ),
        ),
    ]

    admin_endpoints = [
        _endpoint(
            "GET",
            "/v1/admin/overview",
            "Control-plane overview",
            auth=admin_auth,
            description="Counts and sync state for models, keys, jobs, and audit.",
            curl=f'curl -sS -H "Authorization: Bearer {admin}" "$BASE_URL/v1/admin/overview"',
        ),
        _endpoint(
            "GET",
            "/v1/admin/models",
            "Live worker state for enabled models",
            auth=admin_auth,
            description="Supervisor worker state, queue depth, and leases.",
            curl=f'curl -sS -H "Authorization: Bearer {admin}" "$BASE_URL/v1/admin/models"',
        ),
        _endpoint(
            "GET",
            "/v1/admin/models/{model_id}",
            "Live worker state for one model",
            auth=admin_auth,
            curl=f'curl -sS -H "Authorization: Bearer {admin}" '
            '"$BASE_URL/v1/admin/models/fihria-asr-1.7b"',
        ),
        _endpoint(
            "POST",
            "/v1/admin/models/{model_id}/preload",
            "Preload a model worker",
            auth=admin_auth,
            curl=f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
            '"$BASE_URL/v1/admin/models/fihria-asr-1.7b/preload"',
        ),
        _endpoint(
            "POST",
            "/v1/admin/models/{model_id}/unload",
            "Unload an idle model worker",
            auth=admin_auth,
            curl=f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
            '"$BASE_URL/v1/admin/models/fihria-asr-1.7b/unload"',
        ),
        _endpoint(
            "GET",
            "/v1/admin/models/catalog",
            "Stored model catalog",
            auth=admin_auth,
            description=(
                "All definitions in control.sqlite3, including disabled and not-in-TOML entries."
            ),
            curl=f'curl -sS -H "Authorization: Bearer {admin}" "$BASE_URL/v1/admin/models/catalog"',
        ),
        _endpoint(
            "GET",
            "/v1/admin/models/discovery",
            "Model directory discovery state",
            auth=admin_auth,
            description=(
                "Canonical models directory scan, detected snapshots, validation "
                "errors, and summary counts."
            ),
            curl=(
                f'curl -sS -H "Authorization: Bearer {admin}" '
                '"$BASE_URL/v1/admin/models/discovery"'
            ),
        ),
        _endpoint(
            "POST",
            "/v1/admin/models/rescan",
            "Re-scan the canonical models directory",
            auth=admin_auth,
            description=(
                "Validates snapshots, auto-registers/enables new valid models, "
                "updates existing entries, and reports added/updated/removed IDs."
            ),
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
                '"$BASE_URL/v1/admin/models/rescan"'
            ),
        ),
        _endpoint(
            "DELETE",
            "/v1/admin/models/{model_id}",
            "Remove a model or invalid snapshot from the catalogue",
            auth=admin_auth,
            description=(
                "Drains and removes a stored model from the catalogue and supervisor, "
                "or tombstones an invalid snapshot so re-scans do not resurrect it."
            ),
            curl=(
                f'curl -sS -X DELETE -H "Authorization: Bearer {admin}" '
                '"$BASE_URL/v1/admin/models/fihria-asr-1.7b"'
            ),
        ),
        _endpoint(
            "POST",
            "/v1/admin/models/{model_id}/enable",
            "Enable a stored model",
            auth=admin_auth,
            description=(
                "Validates the full manifest, syncs the supervisor, then commits. "
                "Returns 503 without changing state when the supervisor is down."
            ),
            curl=f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
            '"$BASE_URL/v1/admin/models/fihria-asr-1.7b/enable"',
        ),
        _endpoint(
            "POST",
            "/v1/admin/models/{model_id}/disable",
            "Disable a model after draining",
            auth=admin_auth,
            description="Drains active/queued work for the model before stopping its worker.",
            request={"json": {"force": "boolean (optional)"}},
            curl=f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
            '"$BASE_URL/v1/admin/models/fihria-asr-1.7b/disable"',
        ),
        _endpoint(
            "POST",
            "/v1/admin/models/{model_id}/force-stop",
            "Cancel model jobs and stop the worker",
            auth=admin_auth,
            curl=f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
            '"$BASE_URL/v1/admin/models/fihria-asr-1.7b/force-stop"',
        ),
        _endpoint(
            "POST",
            "/v1/admin/models/import/preview",
            "Preview a models.toml import",
            auth=admin_auth,
            description=(
                "Accepts multipart file/toml, raw TOML, or JSON "
                '{"toml": "..."}; returns merge diff without changing state.'
            ),
            request={
                "multipart/form-data": {
                    "file": "models TOML file",
                    "toml": "models TOML text alternative",
                    "apply_toggles": "boolean (optional)",
                },
                "json": {"toml": "TOML text", "apply_toggles": False},
            },
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
                '-F "file=@models.toml" "$BASE_URL/v1/admin/models/import/preview"'
            ),
            notes=["Invalid manifests are reported in the preview and block apply."],
        ),
        _endpoint(
            "POST",
            "/v1/admin/models/import/apply",
            "Apply a validated models.toml import",
            auth=admin_auth,
            description=(
                "Merges by model ID, preserves UI toggles unless apply_toggles is "
                "true, retains missing models flagged not-in-TOML, and blocks "
                "invalid changes."
            ),
            request={
                "multipart/form-data": {
                    "file": "models TOML file",
                    "toml": "models TOML text alternative",
                    "apply_toggles": "boolean (optional)",
                }
            },
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
                '-F "file=@models.toml" "$BASE_URL/v1/admin/models/import/apply"'
            ),
        ),
        _endpoint(
            "GET",
            "/v1/admin/keys",
            "List API keys",
            auth=admin_auth,
            description=(
                "Returns metadata and tombstones only. Secrets and hashes are never returned."
            ),
            curl=f'curl -sS -H "Authorization: Bearer {admin}" "$BASE_URL/v1/admin/keys"',
        ),
        _endpoint(
            "POST",
            "/v1/admin/keys",
            "Create an API key",
            auth=admin_auth,
            description=(
                "Returns the plaintext key exactly once in the create response. "
                "Only a SHA-256 hash is stored."
            ),
            request={
                "json": {
                    "label": "string (required)",
                    "allowed_models": "list of model IDs or aliases, or null",
                    "rate_limit_per_minute": "integer >= 1 (default 60)",
                    "expires_at": "optional ISO-8601 UTC timestamp",
                }
            },
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
                '-H "Content-Type: application/json" '
                '-d \'{"label":"ci","allowed_models":["fihria-asr-1.7b"]}\' '
                '"$BASE_URL/v1/admin/keys"'
            ),
        ),
        _endpoint(
            "GET",
            "/v1/admin/keys/{key_id}",
            "Inspect one API key",
            auth=admin_auth,
            curl=f'curl -sS -H "Authorization: Bearer {admin}" "$BASE_URL/v1/admin/keys/KEY_ID"',
        ),
        _endpoint(
            "PATCH",
            "/v1/admin/keys/{key_id}",
            "Edit API key metadata",
            auth=admin_auth,
            request={
                "json": {
                    "label": "string",
                    "allowed_models": "list or null",
                    "rate_limit_per_minute": "integer >= 1",
                    "expires_at": "ISO-8601 UTC timestamp or null",
                }
            },
            curl=(
                f'curl -sS -X PATCH -H "Authorization: Bearer {admin}" '
                '-H "Content-Type: application/json" '
                "-d '{\"rate_limit_per_minute\":120}' "
                '"$BASE_URL/v1/admin/keys/KEY_ID"'
            ),
        ),
        _endpoint(
            "POST",
            "/v1/admin/keys/{key_id}/rotate",
            "Rotate an API key secret",
            auth=admin_auth,
            description=(
                "Generates a new secret shown once. The previous secret remains "
                "valid during the grace window (default 24h, max 7d, or 0 for "
                "immediate)."
            ),
            request={"json": {"grace_seconds": "integer 0..604800 (default 86400)"}},
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
                '"$BASE_URL/v1/admin/keys/KEY_ID/rotate"'
            ),
        ),
        _endpoint(
            "POST",
            "/v1/admin/keys/{key_id}/revoke-rotation",
            "End key rotation grace immediately",
            auth=admin_auth,
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
                '"$BASE_URL/v1/admin/keys/KEY_ID/revoke-rotation"'
            ),
        ),
        _endpoint(
            "POST",
            "/v1/admin/keys/{key_id}/revoke",
            "Revoke (delete) an API key",
            auth=admin_auth,
            description=(
                "Revokes the key immediately and keeps it as a tombstone. "
                "The key can no longer authenticate. Optionally cancels its jobs."
            ),
            request={
                "json": {"cancel_jobs": "boolean (default false)", "reason": "string"}
            },
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
                '-H "Content-Type: application/json" '
                "-d '{\"cancel_jobs\":true}' "
                '"$BASE_URL/v1/admin/keys/KEY_ID/revoke"'
            ),
            notes=["DELETE /v1/admin/keys/{key_id} is equivalent."],
        ),
        _endpoint(
            "POST",
            "/v1/admin/keys/legacy-notice/ack",
            "Acknowledge the legacy key import notice",
            auth=admin_auth,
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
                '"$BASE_URL/v1/admin/keys/legacy-notice/ack"'
            ),
        ),
        _endpoint(
            "GET",
            "/v1/admin/requests",
            "List all tracked synchronous requests",
            auth=admin_auth,
            description=(
                "Filter by status, model, owner, api_key_label, request_id, "
                "and free-text search."
            ),
            curl=(
                f'curl -sS -H "Authorization: Bearer {admin}" '
                '"$BASE_URL/v1/admin/requests"'
            ),
        ),
        _endpoint(
            "GET",
            "/v1/admin/requests/{request_id}",
            "Inspect one tracked synchronous request",
            auth=admin_auth,
            curl=(
                f'curl -sS -H "Authorization: Bearer {admin}" '
                '"$BASE_URL/v1/admin/requests/REQUEST_ID"'
            ),
        ),
        _endpoint(
            "POST",
            "/v1/admin/requests/{request_id}/cancel",
            "Cancel any tracked synchronous request",
            auth=admin_auth,
            curl=(
                f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
                '"$BASE_URL/v1/admin/requests/REQUEST_ID/cancel"'
            ),
        ),
        _endpoint(
            "GET",
            "/v1/admin/jobs",
            "List all jobs",
            auth=admin_auth,
            description="Filter by status, model, owner, and api_key_label.",
            curl=f'curl -sS -H "Authorization: Bearer {admin}" "$BASE_URL/v1/admin/jobs"',
        ),
        _endpoint(
            "POST",
            "/v1/admin/jobs/{job_id}/cancel",
            "Cancel any job",
            auth=admin_auth,
            curl=f'curl -sS -X POST -H "Authorization: Bearer {admin}" '
            '"$BASE_URL/v1/admin/jobs/JOB_ID/cancel"',
        ),
        _endpoint(
            "DELETE",
            "/v1/admin/jobs/{job_id}",
            "Delete any job",
            auth=admin_auth,
            description="Deletes terminal job metadata and any stored work files.",
            curl=f'curl -sS -X DELETE -H "Authorization: Bearer {admin}" '
            '"$BASE_URL/v1/admin/jobs/JOB_ID"',
        ),
        _endpoint(
            "GET",
            "/v1/admin/errors",
            "Recent gateway errors",
            auth=admin_auth,
            curl=f'curl -sS -H "Authorization: Bearer {admin}" "$BASE_URL/v1/admin/errors"',
        ),
        _endpoint(
            "GET",
            "/v1/admin/audit",
            "Query the bounded audit log",
            auth=admin_auth,
            description="Filter by action, actor_label, target, outcome, since, until.",
            curl=f'curl -sS -H "Authorization: Bearer {admin}" "$BASE_URL/v1/admin/audit"',
        ),
        _endpoint(
            "GET",
            "/v1/admin/catalog",
            "This API reference",
            auth=admin_auth,
            curl=f'curl -sS -H "Authorization: Bearer {admin}" "$BASE_URL/v1/admin/catalog"',
        ),
    ]

    ops = [
        _endpoint(
            "GET",
            "/healthz",
            "Ops liveness",
            auth="none (ops listener)",
            curl='curl -sS "$OPS_BASE_URL/healthz"',
            notes=["Served only on the ops listener, bound to localhost by default."],
        ),
        _endpoint(
            "GET",
            "/readyz",
            "Ops readiness",
            auth="none (ops listener)",
            description=(
                "Checks state directory, job database, control database, catalog "
                "sync state, and supervisor control plane."
            ),
            curl='curl -sS "$OPS_BASE_URL/readyz"',
        ),
        _endpoint(
            "GET",
            "/metrics",
            "Prometheus metrics",
            auth="none (ops listener)",
            curl='curl -sS "$OPS_BASE_URL/metrics"',
        ),
    ]

    internal = {
        "supervisor": [
            _endpoint(
                "GET",
                "/healthz",
                "Supervisor liveness",
                auth="internal bearer token",
            ),
            _endpoint(
                "GET",
                "/readyz",
                "Supervisor readiness",
                auth="internal bearer token",
            ),
            _endpoint(
                "POST",
                "/v1/workers/ensure",
                "Ensure a worker is running and return a lease",
                auth="internal bearer token",
                request={"json": {"request_id": "optional string"}},
            ),
            _endpoint(
                "GET",
                "/v1/workers",
                "List managed workers",
                auth="internal bearer token",
            ),
            _endpoint(
                "GET",
                "/v1/workers/{model_id}",
                "Inspect a managed worker",
                auth="internal bearer token",
            ),
            _endpoint(
                "POST",
                "/v1/workers/{model_id}/release",
                "Release a worker lease",
                auth="internal bearer token",
                request={"json": {"lease_id": "string"}},
            ),
            _endpoint(
                "POST",
                "/v1/workers/{model_id}/preload",
                "Preload a worker",
                auth="internal bearer token",
            ),
            _endpoint(
                "POST",
                "/v1/workers/{model_id}/unload",
                "Unload a worker",
                auth="internal bearer token",
            ),
            _endpoint(
                "POST",
                "/v1/workers/{model_id}/stop",
                "Stop a worker",
                auth="internal bearer token",
            ),
            _endpoint(
                "POST",
                "/v1/catalog",
                "Sync the validated model catalog",
                auth="internal bearer token",
                description=(
                    "Gateway pushes a generation-tagged manifest before committing "
                    "model changes. Changed/disabled workers drain and stop."
                ),
                request={
                    "json": {
                        "generation": "integer >= 0",
                        "manifest": "validated models manifest object",
                        "reason": "enable | disable | force_stop | import | startup | recovery",
                    }
                },
            ),
        ],
        "worker_http": [
            _endpoint(
                "GET",
                "/health",
                "Worker health",
                auth="internal bearer token",
            ),
            _endpoint(
                "GET",
                "/v1/models",
                "Worker model status",
                auth="internal bearer token",
            ),
            _endpoint(
                "POST",
                "/v1/transcribe",
                "Transcribe ordered audio chunks",
                auth="internal bearer token",
                request={
                    "json": {
                        "request_id": "string",
                        "model": {"id": "string", "path": "string"},
                        "chunks": [
                            {"id": "string", "path": "string", "start": 0, "end": 1}
                        ],
                        "options": {"language": "string|null", "adapter_options": {}},
                    }
                },
                notes=["Read-only summary; workers are internal and not published."],
            ),
            _endpoint(
                "GET",
                "/_control",
                "Fake worker test control state",
                auth="internal bearer token",
                notes=["Development/test worker only."],
            ),
        ],
    }

    return {
        "object": "api_catalog",
        "title": "ASR Gateway API Reference",
        "version": "0.1.0",
        "base_url": base_url,
        "auth": {
            "public": "Authorization: Bearer <API key> (asr_<id>_<secret> or legacy key)",
            "admin": "Authorization: Bearer <admin bootstrap key>",
            "admin_ui": "In-memory session cookie after login at /admin/login",
            "ops": "No auth; keep the ops listener on localhost or a private network.",
            "internal": (
                "Authorization: Bearer <worker.internal_token> between gateway, "
                "supervisor, and workers."
            ),
        },
        "live": {
            "models": model_data,
            "api_key_count": key_count,
            "public_docs_enabled": public_docs_enabled,
        },
        "groups": [
            {
                "id": "public",
                "title": "Public API (/v1)",
                "description": "OpenAI-compatible transcription and durable job API.",
                "endpoints": public,
            },
            {
                "id": "admin",
                "title": "Admin API (/v1/admin)",
                "description": "Bearer admin-key JSON API backing the browser UI.",
                "endpoints": admin_endpoints,
            },
            {
                "id": "ops",
                "title": "Ops listener",
                "description": "Liveness, readiness, and Prometheus metrics.",
                "endpoints": ops,
            },
            {
                "id": "supervisor",
                "title": "Supervisor internal contract",
                "description": "Private control plane on the internal Docker network.",
                "endpoints": internal["supervisor"],
            },
            {
                "id": "worker",
                "title": "Worker internal contract",
                "description": "Private worker HTTP contract used by the gateway.",
                "endpoints": internal["worker_http"],
            },
        ],
    }


__all__ = ["build_api_catalog"]
