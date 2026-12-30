# 02: Offline model folder auto-discovery and catalogue

**What to build:** An operator can drop a supported snapshot folder into the canonical models directory and have the stack discover, validate, detect the adapter and runtime family, auto-register and auto-enable the model, and show it in the admin catalogue with readiness, languages, tasks, and capabilities — without editing TOML. Invalid or ambiguous snapshots appear with structured validation reasons and are never started. Discovery is idempotent and path-contained, catalogue state stays synchronized with the supervisor, and discovery/model listings reflect the result.

**Blocked by:** 01 Capability contract and discovery endpoints

**Status:** resolved

- [x] Scanning the canonical models directory detects supported snapshot folders, validates required files/configuration/weights/dtype expectations, detects adapter/runtime, and auto-registers/enables valid models.
- [x] Invalid, incomplete, ambiguous, or out-of-directory snapshots are never started and are reported in the catalogue/admin with actionable validation errors.
- [x] Operators can re-scan, enable, disable, and remove catalogue entries through admin API/UI; catalogue state is synchronized with supervisor state and discovery/model listings.
- [x] Model snapshots remain read-only/offline; no runtime download or hub access is attempted.
- [x] Tests exercise valid/invalid snapshot trees, adapter detection, idempotent re-scan, path containment, supervisor catalogue sync, and discovery/admin visibility using temporary models directories and fake Docker/supervisor seams.

## Comments

- Implemented in `eb3f5fb`: added the stdlib-only read-only snapshot scanner/validator (`model_discovery.py`) with adapter/runtime detection for fihria, moulsot, voxtral-vllm, voxtral-realtime, and hf-generic; added `[manifest] models_dir` config/template support; integrated startup/idempotent rescan, automatic registration/enablement, validation diagnostics for invalid/ambiguous/out-of-directory snapshots, catalogue persistence with removal tombstones, supervisor sync, and admin API/UI rescan/remove/validation views.
- Latest `feat/asr-parity` (`215f25e`) was already an ancestor; `git merge --no-edit feat/asr-parity` reported "Already up to date."
- Verification: `uv run --offline ruff check .` -> all checks passed; `uv run --offline mypy src tests` -> no issues in 178 source files; `uv run --offline pytest -q` -> 1055 passed, 1 warning; `uv run --offline pytest tests/test_model_discovery.py -q` -> 5 passed, 1 warning; `git diff --check` clean.
- Merged into `feat/asr-parity` in `e9defa3` (`--no-ff`, clean). Post-merge verification: `uv run --offline pytest -q` -> 1055 passed, 1 warning; `uv run --offline mypy src tests` -> no issues in 178 source files; `uv run --offline ruff check .` -> all checks passed; `git diff --check` clean.
