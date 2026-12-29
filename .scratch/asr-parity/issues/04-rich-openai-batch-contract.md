# 04: Rich OpenAI-compatible batch contract

**What to build:** Sync transcription and durable jobs expose a richer OpenAI-compatible contract: json/text/verbose_json/srt/vtt responses derived from segments, capability-gated prompt hints, validated temperature, model aliases and capability-aware model listing, structured errors, `stream=true` redirecting callers to the WebSocket endpoint, and consistent enriched result metadata across sync and jobs.

**Blocked by:** 01 Capability contract and discovery endpoints

**Status:** ready-for-agent

- [ ] `/v1/audio/transcriptions` accepts file, model, language, prompt, temperature, response_format (json, text, verbose_json, srt, vtt), and timestamp_granularities; validation errors use the structured error envelope with typed codes.
- [ ] verbose_json returns standard envelopes with task, language, duration, text, and segments (`start`, `end`, `text`, standard metadata); SRT/VTT are rendered correctly server-side from segments.
- [ ] Prompt hints pass only to workers advertising prompt support and are otherwise rejected/ignored according to documented capability rules; temperature accepts a bounded 0–1 range.
- [ ] `GET /v1/models` lists aliases, languages, tasks, and capabilities; model aliases resolve consistently across sync/jobs.
- [ ] HTTP `stream=true` returns a typed error pointing to the WebSocket streaming endpoint; unsupported language/capability requests fail before cold worker start.
- [ ] Durable jobs accept the same option set and return the same enriched result fields where applicable; error codes cover model missing/disabled, unsupported capability/language, invalid audio/no track, limits, timeout, and unsupported streaming flag.
- [ ] Tests cover all formats, field validation, capability-gated prompt, aliases/model listing, error envelopes, sync/job parity, and no unexpected network/GPU use.
