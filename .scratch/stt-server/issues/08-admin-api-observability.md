# 08: Admin API, ops endpoints, metrics, and structured logs

**What to build:** Operators get a minimal admin API protected by a separate admin key, a localhost-bound ops listener with liveness, readiness, and Prometheus metrics, and structured JSON logs with request IDs across gateway, supervisor, and workers. Admin endpoints let operators inspect model/worker state, queue depths, all jobs, and recent errors, and trigger preload/unload. When no admin key is configured, admin endpoints are disabled.

**Blocked by:** 05, 06, 07

**Status:** ready-for-agent

- [ ] Admin routes require the separate admin key. If no admin key is configured, admin routes are disabled and return not found; regular API keys receive `403`, and missing/invalid admin credentials receive `401`. Admin key values never appear in logs.
- [ ] Admin endpoints expose: per-model worker state (`stopped`, `starting`, `running`, `unhealthy`, `stopping`) with queue depth by class and in-flight count; preload and unload actions that call the supervisor and are idempotent; a paginated all-keys job listing with filters and results/error summary; and a bounded in-memory list of recent errors (code, message, model, job ID, request ID, timestamp) containing no secrets, audio, or transcripts.
- [ ] Unloading a busy worker waits for in-flight work to drain before container removal so active requests are not lost; preload starts a stopped model and reports clear errors (`503`) if the supervisor is unavailable.
- [ ] A separate ops listener (default port 9090, bound to localhost in deployment) exposes unauthenticated `GET /healthz` (liveness), `GET /readyz` (readiness: database available, manifest loaded, supervisor reachable), and `GET /metrics` in Prometheus text format. Ops routes are not exposed on the public API listener.
- [ ] Metrics include request counts and latency by endpoint/model/status, queue depth and in-flight calls per model and class, job counts by state, worker states and cold-start counts/durations, processed chunks, and retry/failure counts. Labels stay bounded (no API keys, job IDs, or request IDs as metric labels).
- [ ] Gateway, supervisor, and workers emit structured JSON logs to stdout with timestamp, level, component, request ID, event/message, and relevant model/job/worker IDs, status, duration, and error code. A request ID is generated at the gateway and propagated to internal calls. API key labels (not key values), internal tokens, audio, and transcript content are never logged by default.
- [ ] Compose healthchecks use the live/ready endpoints. Tests cover admin gating and disabled mode, state/action endpoints against fakes, queue/worker/job error data, Prometheus output after representative traffic, readiness failure when the DB or supervisor is unavailable, structured log fields and redaction, and request ID propagation.
