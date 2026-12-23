# 06: Durable async jobs, ingestion modes, cancellation, and retention

**What to build:** Clients submit long audio up to the configured upload/duration limits through a native asynchronous jobs API using multipart upload, base64 JSON for small clips, or an allowlisted internal URL (disabled by default). Jobs are persisted in SQLite, owned by their submitting API key, processed chunk by chunk with persisted progress, retried once for infrastructure failures only, cancellable between chunks, resumable across gateway restarts, and cleaned up so temporary audio is deleted at terminal state and metadata/transcripts expire after the retention period.

**Blocked by:** 05

**Status:** resolved

- [x] `POST /v1/jobs` accepts multipart (`file`, required `model`, optional `language`, `adapter_options`) and JSON (`model`, audio as base64 or URL, optional `language`, `adapter_options`). It applies the same model permission, capability, and language validation as sync requests, enforces the default 200 MB upload and 2 h duration limits, enforces the default 10 MB base64 limit, and returns `202` with a queued job object.
- [x] URL ingestion is disabled when the allowlist is empty. When configured, it enforces the allowlist (host/scheme/port), fetch timeout, redirect policy, size cap, and duration cap, and rejects disallowed URLs before enqueueing.
- [x] Jobs live in a SQLite job store in the state directory with migrations and states `queued`, `running`, `succeeded`, `failed`, and `cancelled`; invalid transitions are rejected. Stored data includes ownership, model, options, timestamps, per-chunk progress/results, final normalized result (`text`, `language`, `duration_seconds`, `segments`, `model`, `chunk_count`), and error details.
- [x] Processing stores and normalizes the upload, runs VAD chunking, executes chunks sequentially per job through the worker manager, persists each chunk result as it completes, stitches segments, and transitions to a terminal state. Sync behavior is unchanged. Audio is retained only while the job is active and deleted at every terminal state.
- [x] `GET /v1/jobs` lists only the caller's jobs, newest first, with pagination/filtering; `GET /v1/jobs/{id}` returns job status and result or error; access by another API key returns `404`. `POST /v1/jobs/{id}/cancel` cancels queued jobs immediately so they are never dispatched, and for running jobs records cancellation so the current chunk finishes, no further chunk is dispatched, and the job ends `cancelled`; cancelling a terminal job returns its current state unchanged. `DELETE /v1/jobs/{id}` removes the owner's job record and result, cancelling active work and deleting its temporary audio first.
- [x] On gateway restart, queued jobs remain queued and interrupted running jobs return to `queued`, resuming from persisted chunk progress without re-running completed chunks. Startup and periodic cleanup remove orphaned audio/temp files with no matching active job and clear stale uploads.
- [x] Infrastructure, cold-start, or worker-crash failures retry the failed chunk once; deterministic validation or worker-reported inference errors fail immediately without retry. Exhausted retries end `failed` with an error code and message.
- [x] Terminal job records and results expire after the configurable retention window (default 7 days) via a periodic cleanup using an injectable clock; audio was already removed at terminal state.
- [x] Default tests run against a temporary SQLite store and state directory with the fake worker and injectable clock, covering all three ingestion modes and URL allowlist rules, limits, response shapes, ownership isolation, queued and running cancellation, delete, restart recovery, retry-once versus no-retry, terminal and orphan cleanup, and retention purge.

## Comments

- Implemented durable async jobs, ingestion modes, cancellation, restart recovery, retries, and retention cleanup in `b0d9a4d` (`Implement durable async jobs API and lifecycle`).
- Addressed code-review findings in `905d7c8` (`Address code review findings for async jobs`): migration 2 for persisted retry budget, response-level language precedence, queued cancel path cleanup, active DELETE abort, malformed URL handling, log fields, and sync model-id logging.
- Addressed follow-up review findings in `688dbb9` (`Make job cancellation safe during blocking audio work`): cooperative cancellation for ffmpeg/probe/VAD work, DELETE waits for in-flight thread work before removing audio, and shutdown during preparation preserves uploads for restart resume.
- Verification: `.venv/bin/ruff check .` clean; `.venv/bin/mypy src tests` clean; `.venv/bin/python -m pytest -q --disable-warnings` -> 361 passed, 1 warning.
