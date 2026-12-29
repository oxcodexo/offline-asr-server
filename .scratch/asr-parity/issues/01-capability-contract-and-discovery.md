# 01: Capability contract and discovery endpoints

**What to build:** A shared capability vocabulary declared by model manifests and adapters, reported by workers, aggregated from the live catalogue and worker state, and exposed through versioned discovery endpoints and model listings. Callers can rely on advertised capabilities, and unsupported requests are rejected deterministically before any cold worker start.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Expanded capability vocabulary covers segments, word timestamps, diarization, translation, speech translation targets, language detection, prompt support, streaming, alignment, refinement, vocal isolation, and dictation readiness; unknown or contradictory declarations are rejected.
- [ ] Workers report their supported capabilities through the worker contract, and the gateway aggregates them with manifest declarations without claiming unavailable features.
- [ ] Sync transcription, durable jobs, streaming-capability checks, and admin/model validation share one capability gate and return structured typed errors before any worker start or cold start, including unsupported language/target combinations.
- [ ] Versioned well-known and API discovery endpoints describe supported endpoints, input formats, events, control messages, features, and limits, generated from live catalogue/worker state.
- [ ] Tests cover capability declaration/reporting, pre-cold-start rejection parity across entry points, truthful discovery output, and deterministic fakes with no GPU or network.
