# 14: MT runtime worker and permissive NMT snapshot support

**What to build:** A production MT worker image serves pre-staged, permissively licensed NMT snapshots for the validated ar/fr/en/es baseline (pluggable snapshot adapter, no default non-commercial NLLB weights). It validates snapshots offline, advertises language pairs/capabilities, loads from the canonical models directory, and plugs into catalogue discovery, supervisor allowlist, preflight, offline bundle, and acceptance checks.

**Blocked by:** 02 Offline model folder auto-discovery and catalogue, 13 Two-stage speech translation pipeline and multi-target API

**Status:** ready-for-agent

- [ ] MT worker package/image validates complete snapshot files/config/dtypes, runs fully offline with forced offline environment, and reports supported pairs/capabilities through the worker contract.
- [ ] At least one permissively licensed NMT snapshot/runtime path is documented and supported for ar/fr/en/es; licence metadata is recorded and non-commercial weights are not the default.
- [ ] Gateway/MT worker handles sentence/segment splitting, batching, timeouts/cancellation, and per-segment error envelopes used by the translation pipeline.
- [ ] Snapshot auto-discovery detects MT model artifacts; supervisor image allowlist, preflight, offline bundle, config templates, and acceptance script cover the new image.
- [ ] Tests use synthetic snapshots/fake runtimes to cover validation, language-pair capability reporting, offline enforcement, error/degradation paths, and packaging inclusion without network/GPU.
