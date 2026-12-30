# 06: WebSocket streaming with gateway-buffered utterances

**What to build:** A versioned WebSocket transcription endpoint lets clients stream PCM or containerized audio with API-key auth, send end/pause/resume controls, and receive status, partial, final/utterance-summary, and error events. Gateway-side VAD/endpointing commits utterances; batch-only models are served through gateway-buffered pseudo-streaming via the existing scheduler and worker contract, with clearly documented semantics, limits, backpressure, and discovery entries.

**Blocked by:** 01 Capability contract and discovery endpoints

**Status:** resolved

- [x] WebSocket endpoint authenticates with API keys (or explicitly supported short-lived stream tickets), accepts raw PCM and containerized media (including WebM/Opus), validates input/limits, and returns typed errors on bad input or auth.
- [x] Control messages handle end-of-input, pause, and resume; the server emits ordered status, partial, final/utterance, and error events with stable session/event identifiers.
- [x] Gateway VAD/endpointing commits utterances and uses the existing scheduler/workers with correct cancellation/cleanup; batch-only models produce documented pseudo-streaming partials/finals.
- [x] Committed finals pass through the existing deterministic post-processing pipeline and preserve raw text; streaming-capability and limits are advertised in discovery/model listings.
- [x] Enforced limits/backpressure cover frame size, session duration, concurrency, and slow consumers without leaking worker capacity.
- [x] Tests drive the real gateway WebSocket endpoint with deterministic fake worker/VAD/clock across happy path, controls, errors, cancellation, limits, and post-processing.

## Comments

- Implemented on `ticket/06-websocket-streaming`: commit `ebfd295` ("Implement WebSocket streaming with gateway-buffered utterances"); merged latest `feat/asr-parity` in `25c4010` (resolved `tests/support.py` helper parameter conflict).
- Added versioned `/v1/audio/stream` WebSocket endpoint with API-key auth, PCM/container input validation, typed fatal/non-fatal errors, stable event IDs/order, end/pause/resume/cancel controls, gateway VAD endpointing through the existing scheduler/worker contract, pseudo-streaming partials, deterministic post-processing seam preserving raw text, bounded limits/backpressure/cleanup, discovery/model streaming metadata, metrics, config templates, `docs/streaming.md`, worker-contract notes, API catalog entry, and ADR 0006.
- Tests: `tests/test_streaming_websocket.py` drives the real gateway endpoint with the fake worker, deterministic VAD and clock across auth/errors, inputs, controls, cancellation/disconnect/worker failures/timeouts, limits, slow consumers, post-processing, and discovery metadata; config default/invalid-limit tests added.
- Verification after merge: `uv run pytest -q` -> 1143 passed, 1 warning; `uv run mypy src tests` -> no issues in 182 files; `uv run ruff check .` -> all checks passed.
- Merged into `feat/asr-parity` in `ed48a4b` (`--no-ff`, clean, no conflict resolution needed). Post-merge offline verification: `uv run --offline pytest -q` -> 1143 passed, 1 warning; `uv run --offline mypy src tests` -> no issues in 182 source files; `uv run --offline ruff check .` -> all checks passed; `git diff --check` clean.
