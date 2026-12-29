# 15: Streaming translated utterance finals

**What to build:** WebSocket streaming sessions can request translation to a caller-selected target language; each committed utterance final is translated through the two-stage MT path and emitted with translated text, detected source language, target language, and utterance boundary/timing metadata. Translated partials are not emitted.

**Blocked by:** 06 WebSocket streaming with gateway-buffered utterances, 13 Two-stage speech translation pipeline and multi-target API

**Status:** ready-for-agent

- [ ] Streaming session options include translation target language and validate it/capability before session work starts, returning typed errors for unsupported targets or model pairs.
- [ ] Committed utterance finals are translated through the MT worker with bounded latency/cancellation and emitted with source/translation metadata preserving utterance boundaries; no translated partials are produced.
- [ ] Translation failure degrades per utterance with typed error metadata while the source final remains available; disconnect/pause/resume/cancel clean up MT work.
- [ ] Discovery/model listing reflects streaming translation support and limits; tests cover translation finals, failure degradation, cancellation, and capability gating with deterministic fake streaming/MT workers.
