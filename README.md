# ASR server

Offline, pluggable speech-to-text server. The public gateway is OpenAI-compatible; model
workers are private and speak a small internal HTTP contract.

## Development

Requires Python 3.12 and `ffmpeg`/`ffprobe` on `PATH`.

```sh
uv sync
uv run pytest
uv run mypy
uv run ruff check .
```

The default tests generate audio fixtures with ffmpeg and talk to the deterministic fake worker
over localhost HTTP. They need no GPU, no downloaded model weights, and no external network
access.

The gateway bundles the MIT-licensed Silero VAD ONNX model in
`src/asr_gateway/assets/` (pinned release and checksum in `PROVENANCE.md`) and runs it on CPU
with `onnxruntime`. VAD threshold (default `0.5`), minimum speech duration (`250` ms), minimum
silence duration (`100` ms), and speech padding (`30` ms) are configurable under `[vad]` in the
gateway config.

## Running the gateway

```sh
cp config/gateway.example.toml config/gateway.toml
cp config/secrets.example.toml config/secrets.toml
cp config/models.example.toml config/models.toml
uv run asr-gateway --config config/gateway.toml --secrets config/secrets.toml
```

The example manifest ships the fake model disabled. To try the full path locally, create the
model directory, enable the entry, and run the fake worker:

```sh
mkdir -p /models/fake-echo
uv run asr-fake-worker --port 9001 --token <internal-token-from-secrets>
```

See `config/` for example files and `docs/worker-contract.md` for the internal worker HTTP
contract. Gateway logs are structured JSON on stdout; every response carries `X-Request-ID` and
the same ID appears in request logs.

## Qwen-HF GPU worker

`worker-qwen-hf` serves fihrIA-ASR 0.6B, fihrIA-ASR 1.7B, and MoulSot v0.3 from read-only local
Hugging Face snapshots using pinned `qwen-asr==0.0.6` and `transformers==4.57.6` offline. Build
the image from `docker/worker-qwen-hf.Dockerfile`; see `docs/worker-qwen-hf.md` for
configuration, adapter options, snapshot validation, error handling, and the documented
real-GPU offline acceptance check using `scripts/check_worker_qwen_hf.py`.
