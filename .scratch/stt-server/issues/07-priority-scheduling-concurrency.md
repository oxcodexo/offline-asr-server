# 07: Two-class scheduling, worker concurrency, and sync wait limits

**What to build:** Each model has a scheduler that keeps interactive sync requests responsive while async jobs run. Sync requests waiting for a model are dispatched ahead of queued async chunks, FIFO within each class, and running chunks are never preempted. Workers can handle a configurable number of in-flight calls (default 1), and sync requests that wait too long — including cold start — return `503` with `Retry-After` instead of hanging. Async submissions are bounded by configurable queue depth.

**Blocked by:** 06

**Status:** ready-for-agent

- [ ] Each model has a scheduler with sync and async priority classes. When capacity is available, waiting sync requests dispatch before queued async chunks; within each class dispatch is FIFO; a running worker call is never preempted. Async jobs are dispatched as chunk-sized worker calls (or a small configured chunk batch), at most one in-flight chunk per job, with the next chunk eligible only after the previous completes. Sync requests send their full chunk list in one worker call.
- [ ] Per-model worker concurrency is configurable in the manifest, defaults to 1, and caps concurrent in-flight worker calls for that model without ever being exceeded. Multiple jobs and sync requests can use available slots according to priority.
- [ ] Cold start and queue wait count toward the sync max wait (default 300 s). A sync request that exceeds it while waiting is removed from the queue, returns an OpenAI-style `503` error with a `Retry-After` header, and its temporary audio is cleaned up; no late dispatch occurs after timeout.
- [ ] Async job submissions are accepted while workers are busy or cold-starting until the configured per-model (or global) queue depth is reached; beyond it, submissions return `503` with `Retry-After`. Queue capacity is released on dispatch/completion so the service recovers automatically.
- [ ] Cancellation and restart behavior stay correct under scheduling: cancelling queued work removes it before dispatch, cancelling a running job prevents its next chunk from being scheduled, and resumed jobs continue from persisted progress. Concurrent requests for the same cold model still share one startup.
- [ ] Scheduler queue depths and in-flight counts are exposed internally for admin endpoints and metrics.
- [ ] Tests use a controllable fake worker that can block, release, delay, and fail calls to prove sync overtakes queued async chunks, FIFO ordering within each class, concurrency limits across jobs, non-preemption, bounded sync wait behind one bounded chunk, `503` + `Retry-After` on timeout, queue-full rejection and recovery, and cancellation interaction.
