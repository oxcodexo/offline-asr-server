# Internal worker HTTP contract

The gateway and model workers talk over a private HTTP contract. Workers are never published
on host ports; they live on the private Compose network and require the internal token on every
endpoint. All paths in requests refer to the shared state volume, which workers mount read-only.

The contract is intentionally small: health, capabilities, and one transcription endpoint.

## Authentication

Every request must carry the internal token:

```http
Authorization: Bearer <internal-token>
```

Missing or invalid tokens return `401` with the worker error envelope.

## Errors

Worker errors use a normalized JSON envelope:

```json
{
  "error": {
    "message": "chunk-000 is not a valid WAV file",
    "type": "worker_error",
    "code": "invalid_request",
    "retryable": false
  }
}
```

Validation failures use `422`; infrastructure or runtime failures use `5xx`.
`retryable` indicates whether a caller may retry the same request:
deterministic request/input or inference errors are `false`, while runtime,
cold-start, and infrastructure failures are `true`.

## `GET /health`

Readiness probe used by the supervisor. A healthy worker returns:

```json
{"status": "ok", "version": "0.1.0"}
```

## `GET /capabilities`

Advertises the worker runtime and adapter abilities:

```json
{
  "worker": "fake",
  "version": "0.1.0",
  "adapters": ["fake"],
  "supports_segments": true,
  "supports_language": true,
  "capabilities": {
    "segments": true,
    "word_timestamps": false,
    "diarization": false,
    "translation": false,
    "speech_translation_targets": [],
    "language_detection": false,
    "prompt_support": false,
    "streaming": false,
    "alignment": false,
    "refinement": false,
    "vocal_isolation": false,
    "dictation_readiness": false
  },
  "languages": []
}
```

The legacy `supports_segments` and `supports_language` fields are retained
alongside the expanded `capabilities` map. Manifest declarations and live
worker reports are intersected by the gateway; an unreachable worker falls back
to the manifest declaration. `translation = true` requires at least one
`speech_translation_targets` entry, and `speech_translation_targets` requires
`translation = true`. `word_timestamps` and `diarization` require
`segments = true`.

## `POST /transcribe`

The gateway sends the model reference it already selected and an ordered chunk list. A
synchronous transcription sends the full chunk list in one call; asynchronous jobs will send
one chunk or a small configured batch per call in a later phase.

Request:

```json
{
  "request_id": "3f0c7d9e8a4b4f0f9f0f3d1b2c3a4e5f",
  "model": {
    "id": "fake-echo",
    "path": "/models/fake-echo"
  },
  "chunks": [
    {
      "id": "chunk-000",
      "path": "/var/lib/asr/requests/3f0c7d9e8a4b4f0f9f0f3d1b2c3a4e5f/chunks/chunk-000.wav",
      "start": 0.0,
      "end": 30.0
    }
  ],
  "options": {
    "language": "en",
    "prompt": "optional domain vocabulary hint",
    "temperature": 0.0,
    "adapter_options": {}
  }
}
```

Fields:

| Field | Meaning |
| --- | --- |
| `request_id` | Gateway request ID, echoed back for correlation. |
| `model.id` | Public model ID selected by the gateway. |
| `model.path` | Model snapshot directory already mounted read-only in the worker. |
| `chunks[].id` | Stable chunk identifier; results are matched by this ID. |
| `chunks[].path` | Path to a normalized 16 kHz mono WAV chunk on the shared state volume; it contains the audio slice for the chunk's span. |
| `chunks[].start` / `end` | Chunk offsets in seconds within the source audio. |
| `options.language` | Optional language hint. |
| `options.prompt` | Optional prompt hint. Sent only when the gateway's effective model capability reports `prompt_support = true`; the gateway rejects unsupported prompt hints before starting a worker. |
| `options.temperature` | Optional decoding temperature, validated by the gateway to the bounded range `0..1`. |
| `options.adapter_options` | Namespaced adapter-specific options, passed through unchanged. |

Response:

```json
{
  "request_id": "3f0c7d9e8a4b4f0f9f0f3d1b2c3a4e5f",
  "model_id": "fake-echo",
  "language": "en",
  "chunks": [
    {
      "id": "chunk-000",
      "text": "normalized transcript text",
      "language": "en"
    }
  ]
}
```

Capability rules:

- A model supports prompt hints only when both its manifest and the live worker
  report advertise `prompt_support = true`. The gateway rejects `prompt` with a
  typed `422 unsupported_capability` error before cold start when support is not
  advertised; workers that do not advertise `prompt_support` may ignore a prompt
  field in direct internal calls.
- `options.temperature` is validated by the gateway as a finite number between
  `0` and `1`. Workers apply it when their adapter supports decoding controls
  (for example `asr_worker_vllm`) and may ignore it otherwise.

Rules:

- The response chunk order and IDs must match the request exactly.
- `text` is the adapter-normalized transcript for that chunk. Empty text is allowed.
- `language` is optional; the gateway reports the response language, falling back to a
  per-chunk language or the requested hint when available.
- Workers must not fabricate timestamps. Segment timestamps are derived by the gateway from
  chunk offsets; empty chunk text is allowed and never replaced with invented text.

## Gateway WebSocket streaming

Workers do not need a streaming transport to serve `/v1/audio/stream`. The
gateway performs VAD, endpointing, chunking, and event shaping, then dispatches
each committed utterance through the normal scheduler and `POST /transcribe`
contract. This is `pseudo_streaming`: a `partial` event is a preview of the
completed worker transcription emitted immediately before its `final`, not
token-level streaming. Workers that declare `capabilities.streaming = true` are
reported with `native_worker_streaming = true` in discovery and stream session
status, but batch workers continue to use the same chunk request path. See
[`docs/streaming.md`](streaming.md) for the endpoint protocol, controls, events,
limits, backpressure, and cleanup semantics.

## Fake worker

The default test harness runs `asr_fake_worker`, which implements this contract without a GPU,
network, or model weights. It validates the request shape and that every chunk is a 16 kHz mono
WAV, then returns deterministic text for each chunk:

```text
fake worker transcribed chunk-000 from 0.00s to 1.00s
```

Test-only control endpoints (also token-protected) inject delays, failures, and empty
transcripts:

- `POST /_control` with `{"delay_seconds": 0.2, "fail_next": 1, "failure_status": 503, "failure_message": "...", "empty_text": false, "empty_text_indices": [1], "capabilities": {...}, "languages": ["en", "fr"]}`
- `DELETE /_control` resets the state.
- `GET /_control` reads the current state.
- `GET /_control/last-request` returns the last transcription request.

## qwen-hf worker

`asr_worker_qwen_hf` implements this contract for fihrIA-ASR 0.6B, fihrIA-ASR
1.7B (`adapter = "fihria"`), and MoulSot v0.3 (`adapter = "moulsot"`) using
the offline qwen-asr Transformers backend. See
[`docs/worker-qwen-hf.md`](worker-qwen-hf.md) for the image build,
configuration, snapshot validation, adapter options, error classification,
and the real-GPU offline acceptance check.

## vLLM worker

`asr_worker_vllm` implements this contract for Voxtral Mini 3B 2507 and
Voxtral Small 24B 2507 (`adapter = "voxtral-vllm"`) using a loopback-only
internal vLLM OpenAI server and the `/v1/audio/transcriptions` endpoint. See
[`docs/worker-vllm.md`](worker-vllm.md) for the pinned image build, vLLM
argument/environment derivation, snapshot validation, adapter options,
bounded concurrency, child-process supervision, error classification, and the
real-GPU offline acceptance check.

## transformers5 worker

`asr_worker_transformers5` implements this contract for Voxtral Realtime 4B
2602 and its Arabic fine-tune (`adapter = "voxtral-realtime"`) and for
supported local Hugging Face ASR snapshots (`adapter = "hf-generic"`) using
pinned `transformers==5.27.1`, `mistral-common[audio]==1.13.1`, and CUDA 13.x
PyTorch offline. It supports ordered chunk lists within the configured chunk
cap, normalizes transcript text and language metadata, classifies
deterministic versus retryable failures, and advertises only batch
transcription (no realtime WebSocket or streaming). See
[`docs/worker-transformers5.md`](worker-transformers5.md) for the pinned
image build, configuration, snapshot validation, adapter options, local
custom-code opt-in, error classification, and the real-GPU offline
acceptance checks for both Realtime snapshots and a small generic model.
