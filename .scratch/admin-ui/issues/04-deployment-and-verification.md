# 04 — Deployment packaging, docs, and verification

Status: resolved

- [x] Jinja2 dependency, docs, vendored HTMX in Docker image.
- [x] `launch_stack.py` and `package_stack.py` generate/preserve `[admin]` bootstrap key in mode 0600.
- [x] Document admin UI, TLS reverse proxy/SSH tunnel warning, key rotation, import workflow.
- [x] Tests cover control store, keys, models/import, sync, UI/security, jobs/admin, launch/package.
- [x] `uv run pytest`, `uv run mypy`, `uv run ruff check .` pass.

## Comments

- Verified with `uv run pytest` (1024 passed, 1 warning), `uv run mypy`
  (169 source files, no issues), and `uv run ruff check .` (all checks passed).
- Work remains uncommitted in the working tree; no new commit SHA was created.
