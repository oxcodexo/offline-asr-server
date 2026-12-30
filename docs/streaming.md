# WebSocket streaming

The gateway exposes a versioned WebSocket endpoint for gateway-buffered speech
transcription:

```text
GET /v1/audio/stream?model=<model-id>
```

Protocol version `1` is advertised by `GET /.well-known/asr-capabilities`,
`GET /v1/capabilities`, and `GET /v1/models` under `streaming`.

## Authentication and query parameters

Authenticate with the same API keys used by the HTTP API, either with
`Authorization: Bearer <key>` or an explicit `api_key` query parameter. Missing,
invalid, expired, or rate-limited keys receive a fatal `error` event before the
socket closes. Keys are also subject to `allowed_models`.

| Parameter | Description |
| --- | --- |
| `model` | Required model ID or alias. |
| `input_format` (or `format`) | `pcm_s16le` (default), `auto`, `wav`, `mp3`, `m4a`, `ogg`, `opus`, `webm`, or `flac`. `auto` sniffs the first non-empty audio frame. |
| `sample_rate` | Must be `16000` when supplied. |
| `channels` | Must be `1` when supplied. |
| `language` | Optional language hint validated against model languages. |
| `adapter_options` | Optional JSON object string passed to the worker. |

Task translation, prompts, acoustic echo cancellation, and unsupported
capabilities are rejected with typed `unsupported_capability` errors. Only
`transcribe` is supported for streaming.

## Audio input

Raw PCM input is 16 kHz mono signed 16-bit little-endian audio. Clients may send
binary frames of any size up to `max_frame_bytes`; the gateway reassembles
512-sample VAD frames internally. Containerized audio (including WebM/Opus) is
accepted as binary frames, buffered within `max_buffered_bytes`, and decoded with
ffmpeg when the client sends `end`.

The gateway runs VAD endpointing over live PCM. Speech runs are committed as
utterances after the configured minimum silence, speech padding, and maximum
utterance duration. Each committed utterance is written as temporary WAV chunks
under `state/streaming/<session_id>` and dispatched through the model's normal
scheduler and `POST /transcribe` worker contract. Work directories are removed
when the session ends, fails, cancels, or disconnects.

## Control messages

Clients send JSON text messages with a `type` field:

- `{"type": "end"}` commits any active utterance, finishes queued work, emits a
  completed `session.status`, and closes with code `1000`.
- `{"type": "pause"}` commits any active PCM utterance and emits a `paused`
  `session.status`. Binary audio received while paused is discarded until
  `resume`.
- `{"type": "resume"}` resumes acceptance of audio and emits a `resumed`
  `session.status`. Resuming a session that is not paused is a non-fatal
  `invalid_control` error.
- `{"type": "cancel"}` cancels queued and in-flight worker calls, emits a
  `cancelled` `session.status`, and closes with code `1000`.

Malformed, oversized, or unknown control messages produce typed events. Invalid
JSON, missing/unknown `type`, and invalid state transitions emit non-fatal
`invalid_control` errors and keep the session open. Oversized messages are fatal
`message_too_large` errors.

## Events

Every event is a JSON object with stable identifiers and ordering:

```json
{
  "type": "final",
  "session_id": "<session-uuid>",
  "event_id": "<session-uuid>:000004",
  "sequence": 4,
  "timestamp": 1700000000.0
}
```

`sequence` increases monotonically per session starting at zero, and `event_id`
is `<session_id>:<sequence padded to 6 digits>`.

Event types:

- `session.status` — `started` includes protocol, model mode,
  `native_worker_streaming`, input format, events, controls, and effective
  limits. Later statuses are `paused`, `resumed`, `completed`, and `cancelled`.
- `partial` — a preview of an utterance transcription. In pseudo-streaming it
  is emitted immediately before the `final` event from the completed worker
  result and carries `final: false`, `stable: false`, `pseudo: true`.
- `final` — the committed utterance transcript. Includes `utterance_id`,
  `utterance_index`, `text`, untouched `raw_text`, `start`, `end`, `language`,
  and `processing` metadata (`applied`, `stages`, `processor`).
- `utterance.summary` — cumulative summary for a committed utterance with the
  running `utterances` count.
- `error` — typed error payload under `error` with `message`, `type`, `param`,
  `code`, and `status_code`, plus `fatal`. Non-fatal errors keep the session
  open.

## Pseudo-streaming semantics

All models, including batch-only workers, are advertised as
`mode = "pseudo_streaming"`. Batch workers keep the unchanged request/response
`POST /transcribe` contract: the gateway performs VAD, endpointing, chunking,
scheduling, and event shaping. Partials are whole-utterance previews emitted just
before the corresponding final, not incremental token or audio streaming from
the worker. `native_worker_streaming` reflects whether the effective model
capability declares worker streaming; a future native streaming transport can
reuse the event and control contract.

Committed final text passes through the deterministic post-processing seam.
The default `IdentityPostProcessor` leaves text unchanged and reports
`processing.applied = false`. The raw worker transcript is always preserved as
`raw_text`, and a processor failure falls back to raw text with an `error`
stage.

## Limits, backpressure, and errors

Defaults are configurable under `[streaming]` in the gateway config and are
advertised in discovery and model listings.

| Setting | Default | Enforcement |
| --- | --- | --- |
| `max_frame_bytes` | `65536` | Per binary WebSocket frame; `frame_too_large` (413, close 1009). |
| `max_message_bytes` | `16384` | Per control text message; `message_too_large` (413, close 1009). |
| `max_session_duration_seconds` | `300` | Wall-clock idle/active deadline and decoded/uploaded audio duration; `session_duration_exceeded` (422, close 4400). |
| `max_concurrent_sessions` | `16` | Process-wide active sessions; `stream_concurrency_exceeded` (429, close 4429). |
| `max_utterance_seconds` | `30` | Maximum utterance/chunk duration before a mid-speech split. |
| `max_pending_utterances` | `2` | Queued utterances awaiting transcription; `stream_backpressure` (503, close 1013). |
| `outgoing_queue_size` | `32` | Bounded outgoing event queue; `slow_consumer` (429, close 4408). |
| `max_buffered_bytes` | `33554432` | Total streamed audio bytes; `buffered_audio_too_large` (413, close 1009). |

Fatal errors emit one typed `error` event and close the socket. Closing an
unclean socket, cancelling, or hitting a fatal limit cancels active worker
calls, releases scheduler capacity, decrements the concurrency counter, and
removes temporary files. Terminal outcomes are counted in
`asr_streaming_sessions_total{model,status}`.

Close codes: `4401` auth, `4403` forbidden model, `4404` unknown model, `4400`
validation/duration, `1009` message/frame size, `4429` concurrency/rate limit,
`4408` slow consumer, `1013` worker timeout/backpressure/unavailable, `1011`
internal failure.
