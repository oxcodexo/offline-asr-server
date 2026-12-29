# 08: Streaming acoustic echo cancellation (AEC)

**What to build:** Streaming sessions can optionally enable acoustic echo cancellation through a documented per-session flag. Clients send tagged microphone and playback-reference audio, and the gateway applies echo cancellation before transcription/endpointing, with limits, capability/diagnostic reporting, and tests.

**Blocked by:** 06 WebSocket streaming with gateway-buffered utterances

**Status:** ready-for-agent

- [ ] Streaming session option enables AEC and accepts the documented tagged microphone/playback-reference frame protocol.
- [ ] Echo cancellation runs before ASR/endpointing and degrades predictably when playback reference is absent or malformed.
- [ ] AEC availability/limits are documented and discoverable; incompatible input or misuse produces typed errors without corrupting session state.
- [ ] Tests cover tagged-frame handling, echo reduction behavior on deterministic synthetic audio, absent/malformed reference handling, and session cleanup/cancellation.
