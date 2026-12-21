# ADR 0004: Gateway-side VAD chunking for uniform segment timestamps

- Status: Accepted
- Date: 2026-12-21

## Context

The API's core response includes segment timestamps and supports `verbose_json`, SRT, and VTT for every model. The Qwen3-ASR family (fihrIA-ASR, MoulSot) does not produce timestamps without an additional forced-aligner model (`Qwen3-ForcedAligner-0.6B`, trained for 11 languages with uncertain Darija quality), and Voxtral transcription outputs may not provide segments. Long recordings also need bounded request sizes and predictable job progress.

## Decision

The gateway normalizes audio to 16 kHz mono WAV with ffmpeg, runs a pinned MIT-licensed Silero VAD ONNX model on CPU via onnxruntime, and groups speech regions at silence boundaries into chunks no longer than the model's `chunk_max_seconds` (default 30 s; mid-speech split only when one speech run exceeds the cap). The worker contract accepts an ordered chunk list and returns per-chunk text/language; the gateway builds segments from chunk offsets. Synchronous requests send the full chunk list in one call; asynchronous jobs dispatch chunk-sized calls so priority, cancellation, and resume operate between chunks. A model manifest can override the chunk cap (for example longer chunks for models with stronger long-form context). No forced-aligner model is bundled in v1.

## Consequences

- Every model gets consistent, offset-derived segment timestamps and SRT/VTT without extra weights or alignment uncertainty.
- Voxtral does not receive one continuous 30-minute context by default; operators can raise its chunk cap per manifest.
- Segment granularity is chunk-level rather than word-level; word timestamps remain out of scope.
- VAD adds a small CPU preprocessing step and shapes worker requests around chunk lists.
