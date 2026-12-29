# 21: Vocal isolation runtime worker and packaging

**What to build:** A production isolated vocal-isolation worker image serves a pre-staged Demucs-style model snapshot offline, validates it, reports capabilities/limits, and integrates with model auto-discovery/catalogue, licence metadata, supervisor allowlist, preflight, offline bundle, and acceptance checks.

**Blocked by:** 02 Offline model folder auto-discovery and catalogue, 20 Vocal isolation pre-processing gateway integration

**Status:** ready-for-agent

- [ ] Vocal-isolation worker runtime image/package validates snapshot files/config/dtypes, enforces offline environment, and reports capabilities/limits through the worker contract.
- [ ] Worker produces cleaned audio in the contract format with input/output duration/format validation and typed error envelopes for invalid input/runtime failure.
- [ ] Snapshot auto-discovery detects isolation model artifacts; licence metadata, image allowlist, preflight, bundle, config templates, and acceptance script include the new image.
- [ ] Scheduling/resource/idle lifecycle behavior respects existing GPU reservation and worker management rules.
- [ ] Tests cover snapshot validation, capability/limit reporting, fake-runtime processing/error paths, catalogue detection, and deployment packaging checks without GPU/network.
