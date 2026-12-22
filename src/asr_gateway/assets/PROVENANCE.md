# Silero VAD ONNX model provenance

- File: `silero_vad.onnx`
- Project: Silero VAD (`https://github.com/snakers4/silero-vad`)
- Pinned release: tag `v6.3`, commit `63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01`
- Source path: `src/silero_vad/data/silero_vad.onnx`
- SHA-256: `f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31`
- License: MIT (see `LICENSE.silero-vad`, copied from the same commit)

The gateway loads this model locally with `onnxruntime` on CPU. It is used for
voice activity detection only; no Torch dependency and no network access are
required at runtime.
