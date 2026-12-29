# 03: Licence metadata and optional acceptance gate

**What to build:** The model catalogue records and displays licence metadata, including commercial-use flags, from manifest/catalogue metadata. By default this metadata is informational; an optional admin/deployment policy can require explicit recorded acceptance before a model is enabled or used, with audit records and clear admin errors.

**Blocked by:** 02 Offline model folder auto-discovery and catalogue

**Status:** ready-for-agent

- [ ] Catalogue entries carry licence metadata (name/identifier, commercial-use flag, source/notes) where known, and unknown licences are visible rather than silently allowed.
- [ ] Informational mode exposes licence state in admin/catalogue without blocking model enable/use.
- [ ] Optional gating policy blocks enable/use until an admin records acceptance; acceptance and revocation are audited and visible through admin API/UI.
- [ ] Non-admin callers cannot view/modify acceptance policy except through permitted discovery metadata, and errors are typed and deterministic.
- [ ] Tests cover metadata display, informational behavior, optional gate enable/use paths, revocation, audit entries, and offline-only operation.
