# 22: Sync request tracking, status/cancel, and retention

**What to build:** Sync transcription requests gain request IDs with status and cancel endpoints, explicit work-may-continue semantics, retention/cleanup, audit/metrics, and admin visibility, matching the observability expectations already provided for durable jobs.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [x] Sync requests accept/return correlation request IDs and persist bounded request status metadata in the control/state store with clear ownership/auth scoping.
- [x] Status and cancel endpoints report accurate states and explicit work-may-continue semantics when an in-flight worker call cannot be force-stopped, consistent with existing cancellation behavior.
- [x] Retention/cleanup removes expired request metadata/artifacts without affecting active work; audit entries and metrics cover tracked requests/cancellations.
- [x] Admin visibility lists/searches tracked requests per existing admin auth rules; regular keys only access their own requests.
- [x] Tests cover request IDs, ownership/auth, status transitions, cancel semantics/degradation, retention cleanup, audit/metrics, and admin visibility using the real app/fake worker/injected clock.

## Comments

- Implemented in `860b3fa`: added bounded sync request metadata storage in `control.sqlite3` (`request_store.py`) with owner/key scoping and terminal retention expiry; wired `POST /v1/audio/transcriptions` to track queued/running/succeeded/failed/cancelled states with request IDs, audit actions (`requests.create`, `requests.complete`, `requests.fail`, `requests.cancel`), and `asr_sync_requests_total` / `asr_sync_request_cancellations_total` metrics. Added public `GET /v1/requests`, `GET /v1/requests/{request_id}`, `POST /v1/requests/{request_id}/cancel` and admin list/detail/cancel APIs plus admin UI visibility (`/admin/requests`) with filters/search. Queued cancel removes work before dispatch (`409 request_cancelled`); in-flight cancel keeps status `running` with `cancel_requested: true` and explicit `work_may_continue: true` until settlement; cleanup removes only expired terminal metadata and preserves active requests. Added API catalog entries and integration tests using the real app, fake worker, and injected clock.
- Merged `feat/asr-parity` (already up to date at `6e21042`).
- Verification: `uv run --offline pytest -q` -> 1029 passed, 1 Starlette/httpx deprecation warning; `uv run --offline pytest tests/test_request_tracking.py -q` -> 5 passed; `uv run --offline mypy` -> no issues in 172 source files; `uv run --offline ruff check .` -> all checks passed; `git diff --check` clean.
