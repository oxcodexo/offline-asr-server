# 11: Language detection reporting contract

**What to build:** Transcription responses report truthful source language detection: workers that natively detect language report language and confidence, callers can override with an explicit source language, and detection failures/unknown results never silently become English. Detection metadata is exposed consistently in verbose_json, jobs, model listings, and discovery.

**Blocked by:** 01 Capability contract and discovery endpoints, 04 Rich OpenAI-compatible batch contract

**Status:** ready-for-agent

- [ ] Worker-native language detection reports language and confidence where available; capability declaration makes detection support explicit.
- [ ] Explicit source language hints override detection, are validated against supported model languages, and return typed errors for unsupported values.
- [ ] Missing/low-confidence/unknown detection returns truthful unknown/missing semantics and never defaults to English silently.
- [ ] Sync and job results expose detection language/confidence consistently; discovery/model listing reflects language-detection capability and supported languages.
- [ ] Tests cover native detection, confidence reporting, override, unknown/never-English behavior, unsupported language rejection, and fake-worker determinism.
