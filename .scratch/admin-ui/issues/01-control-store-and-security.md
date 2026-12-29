# 01 — Control store, key auth, jobs ownership, and security

Status: resolved

- [x] Gateway-owned `control.sqlite3` schema/migrations for models, api_keys, audit_log, metadata.
- [x] Seed from `models.toml` only on empty DB; legacy `[api].keys` import once, then ignored with notice.
- [x] CSPRNG key format/hash/constant-time auth, allowlists, rate limit, expiry, rotation grace, revoke tombstones, metadata.
- [x] Jobs schema migration storing `owner_key_id` + label snapshot; migrate existing jobs by legacy label map; admin cancel/delete.
- [x] Audit log bounded by days/max rows, filterable, never stores secrets.

## Comments

- Verified with `uv run pytest` (1024 passed, 1 warning), `uv run mypy`
  (169 source files, no issues), and `uv run ruff check .` (all checks passed).
- Work remains uncommitted in the working tree; no new commit SHA was created.
