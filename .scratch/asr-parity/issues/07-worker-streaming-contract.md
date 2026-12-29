# 07: Worker streaming contract and capability-routed true streaming

**What to build:** Extend the worker contract with an optional streaming interface so streaming-capable workers can advertise and serve incremental transcription. When a model advertises worker streaming, the gateway WebSocket streaming endpoint routes session audio to that worker; otherwise it falls back to the gateway-buffered path from ticket 06. Capability discovery and tests with a deterministic streaming fake worker cover both paths.

**Blocked by:** 01 Capability contract and discovery endpoints, 06 WebSocket streaming with gateway-buffered utterances

**Status:** ready-for-agent

- [ ] Worker contract defines optional streaming capability and request/event semantics while keeping existing non-streaming workers valid.
- [ ] Workers report streaming support in capabilities; gateway discovery and validation reflect it.
- [ ] WebSocket sessions use the streaming worker path when advertised and fall back to the buffered scheduler path otherwise, with consistent session events and error semantics.
- [ ] Cancellation, disconnect, timeout, and worker failure clean up streaming sessions/leases without leaking capacity.
- [ ] Tests use a deterministic fake streaming worker to prove incremental partials/finals, fallback behavior, capability gating, and cleanup through the real gateway WebSocket endpoint.
