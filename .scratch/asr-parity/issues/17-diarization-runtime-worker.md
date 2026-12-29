# 17: Diarization runtime worker and packaging

**What to build:** A production isolated diarization worker image serves a pre-staged diarization model snapshot, validates it offline, reports duration/speaker limits and capabilities, and plugs into model auto-discovery/catalogue, licence metadata, supervisor allowlist, preflight, offline bundle, and acceptance checks.

**Blocked by:** 02 Offline model folder auto-discovery and catalogue, 16 Diarization gateway stage

**Status:** ready-for-agent

- [ ] Diarization worker runtime image/package validates snapshot files/config/dtypes, enforces offline environment, and reports capabilities/limits through the worker contract.
- [ ] Worker returns speaker labels/segments within advertised speaker/duration limits and typed error envelopes for invalid/oversized input or runtime failure.
- [ ] Snapshot auto-discovery detects diarization model artifacts; licence metadata, image allowlist, preflight, bundle, config templates, and acceptance script include the new image.
- [ ] Resource scheduling respects existing GPU/CPU reservation rules and idle/preload lifecycle behavior.
- [ ] Tests cover snapshot validation, capability/limit reporting, fake-runtime inference/error paths, catalogue detection, and deployment packaging checks without GPU/network.
