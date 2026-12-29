# Admin UI and Dynamic Control Plane — Spec

Status: resolved

## Problem Statement

Operators can only change enabled models and API keys by editing TOML files and
restarting the stack. There is no browser interface for inspecting gateway,
supervisor, worker, job, and error state, no safe way to rotate or revoke keys
without restarting, and no durable control-plane source of truth.

## Solution

The gateway serves a server-rendered admin UI at `/admin` on its existing
public listener. A gateway-owned SQLite database (`control.sqlite3`) becomes
the authoritative source for model enablement, model definitions, API keys,
and the audit log. `models.toml` seeds an empty database on first boot and is
available for explicit, previewed imports; restarts never overwrite UI state.

The same shared service layer backs HTML forms and documented `/v1/admin` JSON
endpoints authenticated with the configured admin key. API keys are stored as
hashes, scoped to canonical model IDs, support creation/edit/rotation/revoke/
expiry, and own asynchronous jobs by stable key ID.

Model changes are validated against the full manifest rules and pushed to the
supervisor through an authenticated catalog-sync endpoint before the gateway
commits the database change. If the supervisor is unavailable, the mutation
fails with `503` and no state changes. Changed/disabled workers drain active
work, stop, and are recreated by the supervisor.

## Requirements

- Admin login uses the existing `[admin]` bootstrap key; in-memory sessions
  with HttpOnly/SameSite cookies, CSRF, login rate limiting, idle and absolute
  timeouts, logout and logout-all.
- Strict CSP (`'self'`), `no-store` on admin responses, security headers,
  autoescaped templates, vendored HTMX/static assets, no Node/CDN.
- Public `/v1/models` filters enabled models by the caller key allowlist.
- Keys: `asr_<public_id>_<secret>`, secret shown once, hash only at rest,
  constant-time verification, prefix/last4 display, labels, canonical allowed
  models (retaining disabled references), rate limit (default 60), optional UTC
  expiry, rotation grace window (default 24h, max 7d, or immediate), early
  rotation revoke, tombstone revoke with optional cancellation of jobs.
- Legacy `[api].keys` from `secrets.toml` are imported once into an empty key
  table and then ignored with a one-time notice.
- Models: enable/disable/force-stop/import preview+apply; no model definition
  CRUD. Disable drains active/queued work then stops worker; force-stop cancels
  jobs. Import merges by ID, retains missing definitions flagged "not in TOML",
  preserves UI toggles unless explicitly applied, and blocks invalid changes.
- Jobs: admin list/filter plus cancel/delete; jobs store `owner_key_id` and a
  label snapshot; existing jobs migrate by legacy label mapping.
- Audit: bounded SQLite log with timestamp, admin label, session ID, target,
  outcome; login success/failure/logout/logout-all, model mutations/import,
  key lifecycle/expiry events. No secrets or request bodies.
- Admin-only API catalog covers public `/v1`, `/v1/admin`, ops endpoints, and
  read-only supervisor/worker internal contracts with copyable curl examples.
- Public `/docs`, `/redoc`, `/openapi.json` disabled by default.
- `launch_stack.py` / `package_stack.py` generate a random `[admin]` key once
  in mode-0600 `config/secrets.toml` and preserve existing secrets.

## Out of Scope

- Model definition CRUD in the UI (definitions come from TOML import).
- Retrying/rerunning jobs from the admin UI.
- Bundled TLS termination (document reverse proxy / SSH tunnel).
