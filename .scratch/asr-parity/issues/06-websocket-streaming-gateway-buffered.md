# 06: WebSocket streaming with gateway-buffered utterances

**What to build:** A versioned WebSocket transcription endpoint lets clients stream PCM or containerized audio with API-key auth, send end/pause/resume controls, and receive status, partial, final/utterance-summary, and error events. Gateway-side VAD/endpointing commits utterances; batch-only models are served through gateway-buffered pseudo-streaming via the existing scheduler and worker contract, with clearly documented semantics, limits, backpressure, and discovery entries.

**Blocked by:** 01 Capability contract and discovery endpoints

**Status:** ready-for-agent

- [ ] WebSocket endpoint authenticates with API keys (or explicitly supported short-lived stream tickets), accepts raw PCM and containerized media (including WebM/Opus), validates input/limits, and returns typed errors on bad input or auth.
- [ ] Control messages handle end-of-input, pause, and resume; the server emits ordered status, partial, final/utterance, and error events with stable session/event identifiers.
- [ ] Gateway VAD/endpointing commits utterances and uses the existing scheduler/workers with correct cancellation/cleanup; batch-only models produce documented pseudo-streaming partials/finals.
- [ ] Committed finals pass through the existing deterministic post-processing pipeline and preserve raw text; streaming-capability and limits are advertised in discovery/model listings.
- [ ] Enforced limits/backpressure cover frame size, session duration, concurrency, and slow consumers without leaking worker capacity.
- [ ] Tests drive the real gateway WebSocket endpoint with deterministic fake worker/VAD/clock across happy path, controls, errors, cancellation, limits, and post-processing.
