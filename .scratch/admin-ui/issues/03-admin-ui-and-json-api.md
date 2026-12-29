# 03 — Admin UI, sessions, JSON API, and catalog

Status: resolved

- [x] Session login/logout/logout-all, CSRF, rate limiting, idle/absolute timeouts, security headers, vendored assets.
- [x] Jinja2 pages: Overview, Models, API Keys, Jobs, Errors, Audit, API Reference.
- [x] `/v1/admin` JSON endpoints for models/keys/jobs/audit/overview/catalog backed by shared service layer.
- [x] API catalog covers public, admin, ops, and supervisor/worker internal contracts with curl.
- [x] Public docs endpoints disabled by default.

## Comments

- Verified with `uv run pytest` (1024 passed, 1 warning), `uv run mypy`
  (169 source files, no issues), and `uv run ruff check .` (all checks passed).
- Work remains uncommitted in the working tree; no new commit SHA was created.
