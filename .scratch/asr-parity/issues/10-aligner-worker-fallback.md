# 10: Aligner worker fallback

**What to build:** A dedicated pre-staged aligner worker produces word-level timing when the selected ASR model/worker lacks native word timestamps. The gateway routes appropriately when an aligner is staged and the language is supported, and alignment failure or absence degrades truthfully to segment timestamps.

**Blocked by:** 02 Offline model folder auto-discovery and catalogue, 09 Word timestamp support and response wiring

**Status:** ready-for-agent

- [ ] An isolated aligner worker runtime image/package validates a pre-staged alignment snapshot, reports supported languages/capabilities, and runs offline with a synthetic snapshot/fake runtime test.
- [ ] Gateway invokes the aligner worker only when the ASR worker lacks native word timestamps and a compatible aligner is staged; capability/language support is enforced before cold start.
- [ ] Alignment timeout/failure/missing-model degrades to segment timestamps with truthful metadata and does not fail the transcription unless the request explicitly requires word timestamps.
- [ ] Aligner model artifacts participate in auto-discovery/catalogue, licence metadata, supervisor image allowlist, preflight, and offline bundle/acceptance scripts.
- [ ] Tests cover routing decisions, per-language capability, degradation, packaging/preflight/bundle inclusion, and deterministic fake runtime behavior.
