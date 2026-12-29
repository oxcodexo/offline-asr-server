# 05: Deterministic transcript post-processing

**What to build:** A gateway post-processing pipeline applies deterministic vocabulary corrections, word replacements, light cleanup/polish, and hallucination-loop collapse with documented ordering and scope, while always retaining the raw transcript. Admin-managed defaults configure the vocabulary and replacement rules, and the pipeline is applied consistently to sync transcription and durable jobs.

**Blocked by:** 04 Rich OpenAI-compatible batch contract

**Status:** ready-for-agent

- [ ] Deterministic stages exist in a documented order for vocabulary correction, word replacement (documented matching scope, single pass, no chaining), cleanup/polish, and hallucination-loop collapse.
- [ ] Raw transcript is always preserved separately from processed text wherever processing runs; processed text and raw text are both retrievable through the batch/job contracts.
- [ ] Admin API/UI can manage default vocabulary and word-replacement rules with bounded validation/limits; rules are audited.
- [ ] Sync and job responses apply the same processing rules and expose truthful metadata about whether processing occurred; worker/translation failures and empty output are not altered in misleading ways.
- [ ] Tests cover rule application, ordering, single-pass behavior, script/whole-word matching, raw preservation, admin management/limits, and sync/job consistency.
