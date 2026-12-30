# 04: Rich OpenAI-compatible batch contract

**What to build:** Sync transcription and durable jobs expose a richer OpenAI-compatible contract: json/text/verbose_json/srt/vtt responses derived from segments, capability-gated prompt hints, validated temperature, model aliases and capability-aware model listing, structured errors, `stream=true` redirecting callers to the WebSocket endpoint, and consistent enriched result metadata across sync and jobs.

**Blocked by:** 01 Capability contract and discovery endpoints

**Status:** resolved

- [x] `/v1/audio/transcriptions` accepts file, model, language, prompt, temperature, response_format (json, text, verbose_json, srt, vtt), and timestamp_granularities; validation errors use the structured error envelope with typed codes.
- [x] verbose_json returns standard envelopes with task, language, duration, text, and segments (`start`, `end`, `text`, standard metadata); SRT/VTT are rendered correctly server-side from segments.
- [x] Prompt hints pass only to workers advertising prompt support and are otherwise rejected/ignored according to documented capability rules; temperature accepts a bounded 0–1 range.
- [x] `GET /v1/models` lists aliases, languages, tasks, and capabilities; model aliases resolve consistently across sync/jobs.
- [x] HTTP `stream=true` returns a typed error pointing to the WebSocket streaming endpoint; unsupported language/capability requests fail before cold worker start.
- [x] Durable jobs accept the same option set and return the same enriched result fields where applicable; error codes cover model missing/disabled, unsupported capability/language, invalid audio/no track, limits, timeout, and unsupported streaming flag.
- [x] Tests cover all formats, field validation, capability-gated prompt, aliases/model listing, error envelopes, sync/job parity, and no unexpected network/GPU use.

## Comments

- Implemented in `51ec024`: added bounded `temperature` validation, capability-gated `prompt` forwarding and worker contract options, `verbose_json` standard segment metadata, server-side SRT/VTT rendering, `stream=true` typed redirect to `/v1/audio/stream`, model alias/listing parity, enriched job persistence/results (`schema v4`), distinct `no_audio_track` errors, API/worker documentation updates, and comprehensive deterministic batch-contract tests.
- Merged `feat/asr-parity` (`65d009c`) in `edbc72b` cleanly; no conflicts required manual resolution.
- Verification after merge: `uv run pytest -q --disable-warnings --maxfail=5 tests` -> 1085 passed, 1 warning; `uv run mypy` -> no issues in 179 source files; `uv run ruff check .` -> all checks passed; `git diff --check` clean.
- Merged into `feat/asr-parity` in `3035322` (`--no-ff`, clean). Post-merge offline verification: `uv run --offline pytest -q --disable-warnings --maxfail=5 tests` -> 1085 passed, 1 warning; `uv run --offline mypy` -> no issues in 179 source files; `uv run --offline ruff check .` -> all checks passed; `git diff --check` clean.
