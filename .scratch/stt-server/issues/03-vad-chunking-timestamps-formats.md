# 03: VAD chunking, timestamped segments, and subtitle formats

**What to build:** Every transcription gets real, offset-derived segment timestamps: the gateway runs a bundled Silero VAD ONNX model on CPU over the normalized audio, groups speech into silence-aligned chunks under the model's chunk cap, sends the ordered chunk list to the worker, and stitches returned chunk text into timestamped segments. Clients can request `verbose_json`, `srt`, and `vtt` in addition to `json` and `text`, and the gateway never invents timestamps when no usable segment data exists.

**Blocked by:** 02

**Status:** resolved

- [x] A pinned MIT-licensed Silero VAD ONNX model and its provenance/license notice are bundled with the gateway and loaded with onnxruntime on CPU, with no Torch dependency and no network access. Detection thresholds and minimum silence/speech/padding settings are configurable with documented defaults.
- [x] The pipeline probes audio duration, runs VAD frame processing, and maps speech regions to sample-accurate time offsets. Consecutive speech regions are grouped at silence boundaries into chunks no longer than the model's `chunk_max_seconds` (default 30 s; manifest override respected). A single speech region longer than the cap is split mid-speech at the least-bad split (preferring the lowest-energy silence or midpoint) so no chunk exceeds the cap. Chunks are written to the state directory and carry exact start/end offsets.
- [x] Chunking is covered with generated audio fixtures for multi-speech-with-silence, one long continuous speech region, a short clip, and silence only. Tests assert chunk caps, silence-boundary grouping, full coverage of speech, and exact offsets. Audio with no detected speech returns an empty transcript with zero segments and does not start a worker.
- [x] The worker transcription contract accepts the ordered chunk list (chunk paths, offsets, options) and returns per-chunk text and optional language. Chunk order is preserved. Sync requests send the full chunk list in one worker call. Empty per-chunk text is preserved or handled deterministically and never replaced with invented text; if a worker returns no usable chunk results, formats that require segments return `422` as unsupported rather than fabricating a segment.
- [x] `verbose_json` returns task, language, duration, and segments with `start`, `end`, and `text`; `srt` and `vtt` are generated from the same segments with correct timestamp formatting, ordering, and sequence numbering. `json` and `text` remain compatible. Language reports the detected or used language when available.
- [x] Tests cover all five response formats through the public API with a fake worker returning multi-chunk results, assert timestamp offsets across silence gaps and mid-speech splits within tolerance, check monotonic segments within duration, and verify golden SRT/VTT output. Upload and staging cleanup behavior is preserved.

## Comments

Implemented in `4ac5ba9`, with code-review fixes in `545cbc9`. Bundled Silero VAD v6.3 ONNX model (pinned commit, checksum, and MIT license in `src/asr_gateway/assets/`) and CPU-only onnxruntime VAD settings (`threshold=0.5`, `min_speech_duration_ms=250`, `min_silence_duration_ms=100`, `speech_pad_ms=30`). Final verification: 152 tests passed, `mypy` and `ruff check .` clean.
