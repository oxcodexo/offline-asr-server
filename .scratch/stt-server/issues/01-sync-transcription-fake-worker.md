# 01: Sync transcription slice with a fake worker runtime

**What to build:** A client can start the gateway with a minimal file-based configuration, list an enabled model, upload a short audio clip to the OpenAI-compatible transcription endpoint, and receive deterministic transcript text from a fake worker over HTTP. This ticket establishes the public API skeleton, the internal worker HTTP contract in its final chunk-list shape, upload normalization, sync duration limits, error envelopes, and the default test harness that needs no GPU or model weights.

**Blocked by:** None (can start immediately)

**Status:** resolved

- [x] Gateway starts from file-based configuration and a minimal model manifest, validates its configuration at startup, emits structured JSON logs to stdout, and returns or correlates a request ID for every request. Secrets are never written to logs.
- [x] Bearer API key authentication protects all `/v1` routes; missing or invalid keys return an OpenAI-style `401` error envelope. `GET /v1/models` returns an OpenAI-style list containing the enabled manifest model IDs. There is no implicit default model.
- [x] `POST /v1/audio/transcriptions` accepts multipart `file` and required `model`, with optional `language`. It supports `response_format=json` (default, `{"text": ...}`) and `text` (plain text). Missing or unknown model returns an OpenAI-style `model_not_found` `404`; missing file or fields returns `422`; unsupported response formats return `422`.
- [x] Uploaded WAV, MP3, M4A, OGG/Opus, WebM, and FLAC files are normalized with ffmpeg to 16 kHz mono WAV in the state directory, and the original upload is removed after normalization succeeds or fails. Undecodable or unsupported audio returns `415`/`422`; probe detects duration; audio longer than the configurable sync cap (default 120 s) returns `422` with a message and error code directing the client to the async jobs endpoint; size over the configured upload cap returns `413`.
- [x] The internal worker contract is documented and implemented as HTTP endpoints for health, capabilities, and transcription, authenticated with an internal token. A transcription request carries the model reference/path already selected for the worker and an ordered list of chunks with file references, start/end offsets, and per-request options; the response returns per-chunk normalized text and optional language. Sync requests send their full chunk list in one call.
- [x] The gateway calls workers through this contract over HTTP. A deterministic fake worker used by default tests echoes chunk text, supports injected delays and failures, and validates the request shape.
- [x] Staging audio is deleted after a successful or failed sync request. Default tests run at the public HTTP seam using generated audio fixtures and the fake worker, requiring no GPU, network, or model weights, and cover success, both response formats, auth, limits, duration rejection, normalization cleanup, and error shapes.

## Comments

Implemented in `212ae05`, with code-review fixes in `2913629` and `a3848d7`. Final verification: 46 tests passed, `mypy` and `ruff` clean.
