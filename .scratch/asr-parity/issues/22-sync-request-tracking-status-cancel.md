# 22: Sync request tracking, status/cancel, and retention

**What to build:** Sync transcription requests gain request IDs with status and cancel endpoints, explicit work-may-continue semantics, retention/cleanup, audit/metrics, and admin visibility, matching the observability expectations already provided for durable jobs.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Sync requests accept/return correlation request IDs and persist bounded request status metadata in the control/state store with clear ownership/auth scoping.
- [ ] Status and cancel endpoints report accurate states and explicit work-may-continue semantics when an in-flight worker call cannot be force-stopped, consistent with existing cancellation behavior.
- [ ] Retention/cleanup removes expired request metadata/artifacts without affecting active work; audit entries and metrics cover tracked requests/cancellations.
- [ ] Admin visibility lists/searches tracked requests per existing admin auth rules; regular keys only access their own requests.
- [ ] Tests cover request IDs, ownership/auth, status transitions, cancel semantics/degradation, retention cleanup, audit/metrics, and admin visibility using the real app/fake worker/injected clock.
