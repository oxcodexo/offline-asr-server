# 23: Batch request profiles

**What to build:** Sync and durable-job transcription support documented request profiles (fast/accurate/reference-style) expressed as options on the existing transcription surface rather than a duplicate endpoint. Profiles select capability combinations such as word timestamps, diarization, translation, and refinement consistently, with validation, discovery/documentation, and truthful metadata about what was applied.

**Blocked by:** 04 Rich OpenAI-compatible batch contract, 09 Word timestamp support and response wiring, 13 Two-stage speech translation pipeline and multi-target API, 16 Diarization gateway stage

**Status:** ready-for-agent

- [ ] Documented request profile option is accepted by sync and durable jobs and maps deterministically to supported capability combinations (timestamps, diarization, translation, refinement) without bypassing capability validation or cold-start checks.
- [ ] Unsupported profile/capability combinations return typed errors before any cold worker start; explicit per-request options combine with profiles according to documented precedence.
- [ ] Responses/job metadata truthfully report applied profile/options and any documented degradation; discovery/config docs list available profiles.
- [ ] Tests cover each profile on sync/jobs, precedence/validation, degradation, and capability rejection using deterministic fake workers.
