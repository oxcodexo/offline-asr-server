# 02: Offline model folder auto-discovery and catalogue

**What to build:** An operator can drop a supported snapshot folder into the canonical models directory and have the stack discover, validate, detect the adapter and runtime family, auto-register and auto-enable the model, and show it in the admin catalogue with readiness, languages, tasks, and capabilities — without editing TOML. Invalid or ambiguous snapshots appear with structured validation reasons and are never started. Discovery is idempotent and path-contained, catalogue state stays synchronized with the supervisor, and discovery/model listings reflect the result.

**Blocked by:** 01 Capability contract and discovery endpoints

**Status:** ready-for-agent

- [ ] Scanning the canonical models directory detects supported snapshot folders, validates required files/configuration/weights/dtype expectations, detects adapter/runtime, and auto-registers/enables valid models.
- [ ] Invalid, incomplete, ambiguous, or out-of-directory snapshots are never started and are reported in the catalogue/admin with actionable validation errors.
- [ ] Operators can re-scan, enable, disable, and remove catalogue entries through admin API/UI; catalogue state is synchronized with supervisor state and discovery/model listings.
- [ ] Model snapshots remain read-only/offline; no runtime download or hub access is attempted.
- [ ] Tests exercise valid/invalid snapshot trees, adapter detection, idempotent re-scan, path containment, supervisor catalogue sync, and discovery/admin visibility using temporary models directories and fake Docker/supervisor seams.
