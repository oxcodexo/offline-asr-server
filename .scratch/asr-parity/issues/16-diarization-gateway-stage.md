# 16: Diarization gateway stage

**What to build:** Sync and durable-job callers can request speaker diarization with optional `num_speakers` hint. The gateway invokes a dedicated diarization worker as a second stage and returns speaker-labelled segments plus a speaker list; limits are advertised, capability-gated before cold start, and any diarization failure preserves the transcript with a typed `diarization_error`.

**Blocked by:** 01 Capability contract and discovery endpoints, 04 Rich OpenAI-compatible batch contract

**Status:** ready-for-agent

- [ ] Request options accept diarization enable and num_speakers hint, validate them, and reject unsupported models/options before any cold worker start.
- [ ] Gateway coordinates a dedicated diarization worker stage through the scheduler/supervisor for sync and jobs, preserving segment timestamps/text and attaching speaker labels plus speaker list.
- [ ] Advertised duration/speaker limits and capability flags are enforced; malformed/out-of-range hints produce typed errors.
- [ ] Diarization timeout/failure/missing-model returns the transcript with a typed diarization_error and truthful metadata; cancellation/cleanup releases worker capacity.
- [ ] Discovery/model listings reflect diarization capability and limits; tests use deterministic fake diarization workers over real gateway/job paths including degradation.
