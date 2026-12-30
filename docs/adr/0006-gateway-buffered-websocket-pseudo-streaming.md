# ADR 0006: Gateway-buffered WebSocket streaming with pseudo-streaming for batch workers

- Status: Accepted
- Date: 2026-12-30

## Context

Clients need live transcription over a WebSocket with partials, finals,
endpointing, and controls. Existing workers expose only the batch `POST /transcribe`
chunk contract, and worker-native streaming transports are a separate future
ticket. The gateway already owns authentication, validation, VAD, chunking,
model scheduling, and worker lifecycle management.

## Decision

Expose versioned `/v1/audio/stream` using the same API-key authentication and
model capability validation as the HTTP API. A session accepts raw 16 kHz mono
`s16le` PCM frames or buffered containerized media (decoded with ffmpeg at
end-of-input). Gateway-side VAD endpoints live PCM, commits each utterance
through the existing per-model scheduler and `WorkerCall`, and emits ordered
`session.status`, `partial`, `final`, `utterance.summary`, and `error` events
with stable session and event IDs.

All models are advertised as `mode = "pseudo_streaming"`: a `partial` is a
preview of the completed worker transcription emitted immediately before its
`final`, not token-by-token worker streaming. Effective model capabilities still
report `native_worker_streaming` so a future worker-streaming transport can reuse
the protocol. Committed finals pass through a deterministic post-processing
seam that guarantees raw-text preservation; the default is identity until the
post-processing pipeline is implemented.

Limits are enforced for frame size, control message size, wall-clock and audio
duration, concurrent sessions, pending utterances, outgoing event queues
(slow consumers), and buffered bytes. Fatal errors, cancellation, and
disconnects cancel worker calls, release scheduler/concurrency capacity, and
delete per-session work files.

## Consequences

- Batch-only workers gain streaming semantics without changing the internal
  worker contract.
- Partials are utterance-level previews, not low-latency token streaming; this
  is documented in discovery and `docs/streaming.md`.
- Containerized audio is decoded at end-of-input rather than incrementally, so
  live container streams only emit events after `end`.
- Pause commits the active PCM utterance and discards audio frames received
  while paused; clients should not rely on paused audio being buffered.
- The event/control/protocol shape is stable for a later ticket that adds
  optional worker-native streaming and the full deterministic post-processing
  pipeline.
