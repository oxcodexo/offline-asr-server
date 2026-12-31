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

## vLLM GPU worker

`worker-vllm` serves Voxtral Mini 3B 2507 and Voxtral Small 24B 2507 from read-only local
snapshots using the pinned `vllm/vllm-openai:v0.35.0` image, `mistral-common[audio]`, and a
loopback-only internal vLLM OpenAI server. Build the image from
`docker/worker-vllm.Dockerfile`; see `docs/worker-vllm.md` for configuration, vLLM
argument/audio-limit derivation, snapshot validation, adapter options, bounded chunk
concurrency, child-process supervision, error handling, GPU sizing guidance, and the documented
real-GPU offline acceptance check using `scripts/check_worker_vllm.py` for both snapshots.

## Transformers 5 GPU worker

`worker-transformers5` serves Voxtral Realtime 4B 2602, Voxtral Realtime 4B Arabic, and
compatible generic Hugging Face ASR snapshots from read-only local snapshots using pinned
`transformers==5.27.1` and `mistral-common[audio]==1.13.1` offline. Build the image from
`docker/worker-transformers5.Dockerfile`; see `docs/worker-transformers5.md` for
configuration, snapshot validation, adapter options, local custom-code opt-in, error
handling, and the documented real-GPU offline acceptance checks for both Realtime snapshots
and one small generic model using `scripts/check_worker_transformers5.py`.

## Supervisor and Docker Compose

`compose.yaml` starts only the public gateway and the private supervisor; the supervisor
creates, health-checks, recreates, and idle-unloads one Docker container per enabled model from
pinned runtime images on the private `asr_internal` network. Only the gateway publishes ports
(`8080` public, `127.0.0.1:9090` ops) and the supervisor is the only service with Docker socket
access. The gateway joins both `asr_internal` and a non-internal `asr_edge` network because Docker
only publishes ports through a non-internal bridge with a gateway. Copy `config/gateway.example.toml`, `config/supervisor.example.toml`,
`config/models.example.toml`, and `config/secrets.example.toml` to non-example files, prepare the
host `/models` and `/var/lib/asr` directories, build the desired worker image with the tag in
`config/supervisor.toml`, then run `docker compose up -d --build`.

See `docs/supervisor.md` for lifecycle settings, API and readiness behavior, structured logging,
and the Docker-host verification script `scripts/verify_docker_stack.py` that demonstrates
request-triggered worker creation, health, transcription, and idle removal.

## Offline deployment

For the air-gapped Ubuntu target, the current minimal code-only stack is built reproducibly with
`scripts/package_stack.py`, producing an `asr-server/` folder/archive containing `launch_stack.py`,
canonical `stack.toml`, config templates, an empty `models/` directory, and a pre-created
`config/secrets.toml`. Existing Docker images and model snapshots are expected on the target; no
images or weights are shipped. Edit `stack.toml` for the API/ops ports (defaults `1111`/`1112`) and
models directory, add API keys in `config/secrets.toml`, and launch with `sudo python3 launch_stack.py`
on the target. First-run secrets include a generated `[admin]` bootstrap key for the browser admin UI
at `/admin` and the `/v1/admin` JSON API (models, API keys, jobs, errors, audit, and the full API
reference); use an SSH tunnel or TLS reverse proxy, never expose `/admin` on untrusted plain HTTP.
The API reference itself is public at `/admin/catalog` (also `/catalog`,
`/admin/api-reference`, and `/api-reference`) and requires no login.
The authoritative model/key/audit state lives in `state/control.sqlite3`, seeded once from
`models.toml` and managed through the UI/API (including previewed TOML imports and key rotation).
The legacy full-image bundle workflow remains available for explicitly transferring
images: `compose.prod.yaml` is the image-only production Compose definition (no build directives,
`pull_policy: never`), and `scripts/build_offline_bundle.py` builds the pinned gateway, supervisor,
and three worker images on a connected Linux host and assembles a verified offline bundle with
compressed image tarballs, `compose.yaml`, example configs, scripts, docs, and SHA-256 checksums.
On the target, `scripts/preflight.py --dry-run` or the real preflight validates the host, then
`scripts/load_images.py`, `scripts/start_stack.py`, `scripts/status_stack.py`, `scripts/logs_stack.py`,
and `scripts/stop_stack.py` manage the legacy stack. On the target with real weights,
`scripts/smoke_models.py` checks all enabled models with bundled speech fixtures and
`scripts/load_test.py` benchmarks concurrent sync/async traffic with latency percentiles and
thresholds. See `docs/deployment.md` for the reproducible minimal package layout, transfer,
offline Hugging Face snapshot preparation (including Voxtral `params.json`/`tekken.json` and
BF16-only baseline), secrets, admin UI/key management/model imports and TLS guidance, GPU placement
and reservations, backups, retention, metrics/admin API, troubleshooting, and release checks.
