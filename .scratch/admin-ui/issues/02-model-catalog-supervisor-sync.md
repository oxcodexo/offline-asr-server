# 02 — Dynamic model catalog and supervisor sync

Status: resolved

- [x] Shared model catalog service: enable/disable/force-stop/import preview+apply with full validation.
- [x] Supervisor authenticated catalog sync endpoint and dynamic WorkerManager apply/reconcile.
- [x] Push catalog before gateway DB commit; 503 on unavailable supervisor; auto re-push on recovery.
- [x] `/readyz` uses control DB and catalog sync state rather than manifest-file equality.
- [x] Public `/v1/models` filters by enabled model + key allowlist; route rejects disabled models.

## Comments

- Verified with `uv run pytest` (1024 passed, 1 warning), `uv run mypy`
  (169 source files, no issues), and `uv run ruff check .` (all checks passed).
- Work remains uncommitted in the working tree; no new commit SHA was created.
