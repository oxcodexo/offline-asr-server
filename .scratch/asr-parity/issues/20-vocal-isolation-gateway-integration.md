# 20: Vocal isolation pre-processing gateway integration

**What to build:** Callers can request vocal-isolation pre-processing via a documented request option or audio-cleanup endpoint; the gateway invokes a dedicated isolation worker before transcription for sync and durable jobs, with capability gating, typed errors, limits, and discovery. Deterministic fake workers verify the path end-to-end.

**Blocked by:** 01 Capability contract and discovery endpoints, 04 Rich OpenAI-compatible batch contract

**Status:** ready-for-agent

- [ ] Request option and/or audio-cleanup endpoint accepts audio, validates limits/options, and rejects unavailable isolation capability with a typed error before cold start.
- [ ] Gateway invokes the dedicated isolation worker stage through scheduler/supervisor, then feeds the cleaned audio through the existing normalization/VAD/chunking/transcription pipeline for sync and jobs.
- [ ] Timeout/failure/cancellation returns typed errors or documented degradation without retaining stale artifacts or leaking worker capacity.
- [ ] Discovery/model listings expose isolation capability/limits; tests cover happy path, capability rejection, failure/cancellation, and sync/job integration using deterministic fake worker/audio.
