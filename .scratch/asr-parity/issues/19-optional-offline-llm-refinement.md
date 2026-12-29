# 19: Optional offline LLM refinement

**What to build:** Operators can configure an offline/loopback OpenAI-compatible LLM endpoint for transcript refinement, disabled by default. Callers can request refinement; the gateway returns refined text alongside the preserved raw transcript, falls back cleanly on timeout/failure, and exposes metrics/admin configuration without requiring cloud access.

**Blocked by:** 05 Deterministic transcript post-processing

**Status:** ready-for-agent

- [ ] Admin configuration manages refinement enablement/endpoint/model/timeout/bounds; disabled by default and usable only with an operator-configured offline/loopback-compatible endpoint.
- [ ] Refinement request option applies to supported sync/job requests, validates bounds/capability, and preserves raw + refined text separately with truthful metadata.
- [ ] Endpoint failures/timeouts produce deterministic fallback to raw text with typed/metricked degradation; cancellation/cleanup and rate limits behave consistently.
- [ ] Discovery/admin reflects refinement availability without claiming it when unconfigured.
- [ ] Tests use a fake local OpenAI-compatible endpoint to cover disabled-by-default, happy path, timeout/failure fallback, raw preservation, config validation, and metrics.
