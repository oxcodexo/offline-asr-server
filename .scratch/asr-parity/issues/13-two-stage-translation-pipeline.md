# 13: Two-stage speech translation pipeline and multi-target API

**What to build:** Callers can translate audio through `/v1/audio/translations` with an optional `target_language` (defaulting to `en` for OpenAI compatibility). The gateway orchestrates ASR transcription with source language auto-detection followed by a dedicated MT worker stage, supports the validated ar/fr/en/es baseline and extensible installed pairs, normalizes/dialect-maps language codes, preserves segments and timestamps, returns source transcript/detected-language metadata, and degrades per segment instead of discarding a transcript. Sync and durable jobs are covered; a deterministic fake MT worker proves the end-to-end path.

**Blocked by:** 04 Rich OpenAI-compatible batch contract, 11 Language detection reporting contract

**Status:** ready-for-agent

- [ ] `/v1/audio/translations` accepts the standard OpenAI fields plus optional `target_language` defaulting to `en`, validates target/source pairs against capabilities before cold start, and returns typed errors for unsupported targets/pairs.
- [ ] Two-stage orchestration runs ASR (with worker-native detection or explicit/overridden source language) then a dedicated MT worker through the scheduler/supervisor with capability/lease/cancellation discipline.
- [ ] Validated ar/fr/en/es pairs work when installed MT models support them; BCP-47 normalization and ary/dialect-as-Arabic source handling are deterministic; additional installed pairs are allowed.
- [ ] Responses include translated text, source detected language, target language, source transcript metadata, and segments preserving ASR timestamps; per-segment MT failure degrades visibly while retaining source text.
- [ ] Sync and durable job entries accept and return the same translation fields; tests use deterministic fake MT/ASR workers over the real gateway/job paths.
