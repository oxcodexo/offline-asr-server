# 12: Optional LID fallback worker

**What to build:** When the selected ASR model cannot detect language and a LID model is staged, the gateway runs a dedicated isolated LID worker to determine source language before transcription/translation. LID failure remains truthful/unknown and never silently assumes English.

**Blocked by:** 02 Offline model folder auto-discovery and catalogue, 11 Language detection reporting contract

**Status:** ready-for-agent

- [ ] Dedicated LID worker runtime image/package validates a pre-staged LID snapshot, reports supported languages/capabilities, and runs offline with synthetic/fake runtime tests.
- [ ] Gateway chooses worker-native detection when available; otherwise uses a compatible staged LID worker, with capability and language checks before cold start.
- [ ] LID timeout/failure/absence produces truthful unknown or typed error behavior (never English fallback), with clean cancellation/cleanup.
- [ ] LID model artifacts participate in auto-discovery/catalogue, licence metadata, image allowlist, preflight, and offline bundle/acceptance scripts.
- [ ] Tests cover routing precedence, confidence/unknown handling, failures, packaging inclusion, and deterministic fake worker behavior.
