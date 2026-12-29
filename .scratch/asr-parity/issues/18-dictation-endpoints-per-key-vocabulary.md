# 18: Dictation endpoints and per-key vocabulary

**What to build:** Server-side dictation endpoints expose per-API-key preference and vocabulary data with admin-managed defaults, plus dictation model list/readiness derived from catalogue/worker state. Stored per-key vocabulary/replacements are validated, bounded, audited, auth-isolated, and applied through the deterministic post-processing pipeline for that key's transcriptions.

**Blocked by:** 02 Offline model folder auto-discovery and catalogue, 05 Deterministic transcript post-processing

**Status:** ready-for-agent

- [ ] Dictation endpoints provide model listing/readiness and CRUD for prefs/vocabulary scoped to the calling API key, stored durably in the control store with migrations.
- [ ] Admin-managed defaults exist with documented precedence for per-key values; malformed/oversized entries return typed validation errors and limits are enforced.
- [ ] Stored vocabulary/replacement entries are applied to that key's transcriptions through the deterministic post-processing pipeline, with raw transcript retained; no cross-key leakage occurs.
- [ ] Admin access to defaults and audit visibility are separated from regular API-key access; rate limits/auth/security behavior matches existing API-key conventions.
- [ ] Tests cover CRUD, per-key isolation, admin defaults/precedence, validation limits, transcription effect, audit entries, and readiness reporting using the real app/control store.
