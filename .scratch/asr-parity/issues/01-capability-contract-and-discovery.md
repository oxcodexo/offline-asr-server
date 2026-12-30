# 01: Capability contract and discovery endpoints

**What to build:** A shared capability vocabulary declared by model manifests and adapters, reported by workers, aggregated from the live catalogue and worker state, and exposed through versioned discovery endpoints and model listings. Callers can rely on advertised capabilities, and unsupported requests are rejected deterministically before any cold worker start.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [x] Expanded capability vocabulary covers segments, word timestamps, diarization, translation, speech translation targets, language detection, prompt support, streaming, alignment, refinement, vocal isolation, and dictation readiness; unknown or contradictory declarations are rejected.
- [x] Workers report their supported capabilities through the worker contract, and the gateway aggregates them with manifest declarations without claiming unavailable features.
- [x] Sync transcription, durable jobs, streaming-capability checks, and admin/model validation share one capability gate and return structured typed errors before any worker start or cold start, including unsupported language/target combinations.
- [x] Versioned well-known and API discovery endpoints describe supported endpoints, input formats, events, control messages, features, and limits, generated from live catalogue/worker state.
- [x] Tests cover capability declaration/reporting, pre-cold-start rejection parity across entry points, truthful discovery output, and deterministic fakes with no GPU or network.

## Comments

- Implemented in `23566f9`: added the shared capability vocabulary, normalization/contradiction validation, manifest defaults, live worker reporting/contract validation, manifest × worker capability/language aggregation, and one shared request gate used by sync transcription, durable jobs, and model/admin surfaces with structured typed errors before worker start or cold start. Added versioned public `GET /.well-known/asr-capabilities` and authenticated `GET /v1/capabilities` discovery documents generated from live catalogue/worker state, enriched `/v1/models` and admin model listings, updated worker `/capabilities` responses, and added deterministic capability contract/discovery tests.
- Merged `feat/asr-parity` (`99a0251`) in `672a6ca`, resolving the `app.py` conflict by preserving ticket 22 sync request tracking while retaining live capability resolution, discovery endpoints, expanded request fields, and the shared pre-cold-start gate.
- Verification: `uv run pytest -q --disable-warnings` -> 1050 passed, 1 warning; `uv run pytest tests/test_capability_contract.py tests/test_request_tracking.py tests/test_logging.py tests/test_manifest.py tests/test_auth_and_models.py -q --disable-warnings` -> 78 passed, 1 warning; `uv run mypy src tests` -> no issues in 176 source files; `uv run ruff check .` -> all checks passed; `git diff --check` clean.
- Merged into `feat/asr-parity` in `e753db4` (`--no-ff`, clean). Post-merge verification: `uv run --offline pytest -q --disable-warnings` -> 1050 passed, 1 warning; `uv run --offline mypy src tests` -> no issues in 176 source files; `uv run --offline ruff check .` -> all checks passed; `git diff --check` clean.
