# ADR 0003: Hybrid API with durable key-scoped jobs and two-class per-model queues

- Status: Accepted
- Date: 2026-12-21

## Context

External applications benefit from the OpenAI-compatible transcription endpoint and standard response formats, but long files (up to about two hours) cannot be handled reliably in one synchronous HTTP request, and the service needs job polling, cancellation, ownership, and retention. With one worker per model, queued long jobs could starve short interactive requests. The offline host has no external queue/database infrastructure.

## Decision

Expose a hybrid API: OpenAI-compatible synchronous transcription capped at `sync_max_duration` (default 120 s; longer requests get 422 pointing to jobs) plus a native asynchronous jobs API (`POST /v1/jobs` and job lifecycle endpoints) with normalized JSON results. Persist jobs, ownership, chunk progress, and results in SQLite on a shared state volume owned by the gateway, with per-API-key ownership and admin visibility. Audio is accepted as multipart, base64 for small clips, or allowlisted internal URL (disabled by default). Jobs are scheduled per model with two priority classes: synchronous interactive requests before queued async chunks, FIFO within each class, non-preemptive, with configurable worker concurrency (default 1) and a sync max wait returning 503 with Retry-After. Infrastructure failures retry once; deterministic errors do not. Audio is deleted at terminal state; metadata/transcripts are retained seven days by default. Job state survives gateway restart by resuming from persisted chunk progress.

## Consequences

- Clients get both drop-in OpenAI compatibility for short clips and robust long-audio handling.
- SQLite and the filesystem state directory must be reliable and included in backups; single gateway instance only.
- Two-class scheduling favors interactive latency over strict arrival fairness; async jobs may wait behind sync bursts.
- Webhooks, streaming, and word-level timestamps remain out of scope for v1.
