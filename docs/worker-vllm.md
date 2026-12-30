# worker-vllm: Voxtral Mini 3B and Small 24B

`worker-vllm` is the offline GPU worker for the Voxtral Mini 3B 2507 and
Voxtral Small 24B 2507 snapshots (`adapter = "voxtral-vllm"`). It serves the
internal worker contract (`/health`, `/capabilities`, `/transcribe`) through a
thin adapter over an internal vLLM OpenAI server bound to loopback inside the
worker container.

## Image

The image is defined in `docker/worker-vllm.Dockerfile`:

- Based on the pinned `vllm/vllm-openai:v0.35.0` image (CUDA 13.2, Python
  3.14) with its index digest pinned in the `FROM` line.
- Installs pinned `mistral-common[audio]==1.13.1` and the repository's worker
  adapter package. No model weights, config, or secrets are copied into the
  image.
- Forces `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `HF_HUB_DISABLE_TELEMETRY=1`, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`,
  `HF_DATASETS_OFFLINE=1`, `DO_NOT_TRACK=1`, `VLLM_NO_USAGE_STATS=1`, and
  `VLLM_DO_NOT_TRACK=1` in the image and again in both runtime processes.
- Runs as the non-root `vllm` user from the base image.
- Exposes only the worker API port (`9002`) to the private Compose network.
  The internal vLLM server always binds `127.0.0.1:8000` inside the container
  (`ASR_VLLM_PORT` changes that internal loopback port only); it is never
  published or exposed outside the container.
- Entrypoint `asr-worker-vllm` validates configuration and the model snapshot,
  then launches two supervised children: `vllm serve ...` and the worker API
  (`asr-worker-vllm serve`). It forwards `SIGTERM`/`SIGINT` to both child
  process groups, reports child failures with structured logs, and exits
  non-zero if either child fails.

Build from the repository root:

```sh
docker build -f docker/worker-vllm.Dockerfile -t asr/worker-vllm:0.35.0 .
```

## Configuration

Required settings can be supplied as environment variables or CLI flags (CLI
flags override the environment; `--token` overrides
`ASR_WORKER_INTERNAL_TOKEN`):

| Setting | Environment variable | CLI flag | Default |
| --- | --- | --- | --- |
| Model ID / vLLM served model name | `ASR_WORKER_MODEL_ID` | `--model-id` | required |
| Snapshot path (absolute inside container) | `ASR_WORKER_MODEL_PATH` | `--model-path` | required |
| Adapter (must be `voxtral-vllm`) | `ASR_WORKER_ADAPTER` | `--adapter` | required |
| Internal bearer token | `ASR_WORKER_INTERNAL_TOKEN` | `--token` | required |
| GPU ID (container device / logging context) | `ASR_WORKER_GPU_ID` | `--gpu-id` | `0` |
| vLLM GPU memory utilization | `ASR_WORKER_GPU_MEMORY_UTILIZATION` | `--gpu-memory-utilization` | `0.9` |
| vLLM tensor parallel size | `ASR_WORKER_TENSOR_PARALLEL_SIZE` | `--tensor-parallel-size` | `1` |
| Default chunk concurrency | `ASR_WORKER_BATCH_SIZE` | `--batch-size` | `8` |
| Maximum model length override | `ASR_WORKER_MAX_MODEL_LEN` | `--max-model-len` | snapshot `max_position_embeddings`, else `32768` |
| Maximum chunk duration (seconds) | `ASR_WORKER_CHUNK_MAX_SECONDS` | `--chunk-max-seconds` | `30` |
| Worker listen host | `ASR_WORKER_HOST` | `--host` | `0.0.0.0` |
| Worker listen port | `ASR_WORKER_PORT` | `--port` | `9002` |
| Internal vLLM loopback port | `ASR_VLLM_PORT` | `--vllm-port` | `8000` |
| Startup readiness timeout (seconds) | `ASR_VLLM_STARTUP_TIMEOUT_SECONDS` | `--vllm-startup-timeout` | `300` |
| Per-chunk vLLM HTTP timeout (seconds) | `ASR_VLLM_REQUEST_TIMEOUT_SECONDS` | `--vllm-request-timeout` | `300` |
| Worker ID used in logs | `ASR_WORKER_ID` | `--worker-id` | `worker-vllm` |
| Log level | `ASR_WORKER_LOG_LEVEL` | `--log-level` | `INFO` |

Manifest `adapter_options` supplies `batch_size` and/or `max_model_len` at
worker startup. Explicit `ASR_WORKER_BATCH_SIZE` / `ASR_WORKER_MAX_MODEL_LEN`
values (or CLI flags) override the manifest adapter options.

Logs are structured JSON on stdout and include `worker_id`, `model_id`,
`request_id`, and `chunk_count` where applicable. Audio bytes, transcript text,
and the internal token are never logged by default.

## vLLM arguments and audio limits

The worker derives the internal vLLM command from the worker configuration and
snapshot:

```sh
vllm serve /models/<snapshot> \
  --served-model-name <model_id> \
  --tokenizer-mode mistral \
  --config_format mistral \
  --load_format mistral \
  --gpu-memory-utilization <fraction> \
  --tensor-parallel-size <size> \
  --max-model-len <effective_max_model_len> \
  --host 127.0.0.1 --port <vllm_port>
```

`--max-model-len` prefers the explicit worker configuration or manifest
`adapter_options.max_model_len`, then the snapshot's `params.json`
`max_position_embeddings`, then `32768`.

vLLM's audio upload/decode guards are raised from the chunk cap with a safety
margin so a maximum-size chunk is never rejected by the internal server:

- `VLLM_MAX_AUDIO_CLIP_FILESIZE_MB`: at least `25` MB; otherwise 1.5x the
  chunk's 16 kHz mono 16-bit PCM size plus 1 MiB.
- `VLLM_MAX_AUDIO_DECODE_DURATION_S`: at least `600` seconds; otherwise 1.5x
  the chunk cap plus 30 seconds.
- `VLLM_MAX_AUDIO_DECODE_BYTES`: at least 256 MiB and twice the clip-size
  limit.

For the default 30-second chunk cap these remain the vLLM defaults (25 MB,
600 s, 256 MiB). For example, a 3600-second cap raises them to 166 MB, 5430 s,
and 2 x 166 MiB.

## Startup snapshot validation

Before launching the worker API, startup validates the mounted snapshot
directory read-only and fails clearly with `invalid_snapshot` (`422`,
non-retryable) if anything required is missing, unreadable, or malformed:

- Required files: `config.json`, `params.json`, `tekken.json`, and BF16
  safetensors weights.
- `config.json` must describe a Voxtral configuration
  (`model_type = "voxtral"`, `VoxtralForConditionalGeneration`) declaring
  `bfloat16`/`bf16` weights.
- `params.json` must contain a positive `max_position_embeddings` (and a valid
  `vocab_size` when present).
- `tekken.json` must contain a non-empty `vocab`, a config object, and 16 kHz
  audio metadata when present.
- Optional `preprocessor_config.json` and `generation_config.json` are
  validated when present (16 kHz sampling, 30-second reference chunk length,
  object shape).
- Accepted weight layouts are `consolidated.safetensors`,
  `consolidated*.safetensors` shards (or their index),
  `model.safetensors`, or HF `model.safetensors.index.json` shards. Every
  tensor must be BF16, except that the audio tower positional embedding
  (`audio_tower.embed_positions.weight`) may remain F32 when the file also
  contains BF16 weights. Safetensors headers, dtypes, offsets, and file sizes
  are validated without modifying the snapshot.

After snapshot validation, startup waits for the internal vLLM `/health`
endpoint within `ASR_VLLM_STARTUP_TIMEOUT_SECONDS`. A missing or failing
snapshot fails with `invalid_snapshot`; a readiness timeout fails startup
with retryable `startup_failed`.

## Adapter and options

`voxtral-vllm` sends one multipart request per chunk to the loopback vLLM
`/v1/audio/transcriptions` endpoint with `model`, `file` (the validated WAV
chunk), `response_format=verbose_json`, and optional `language`, `temperature`,
`prompt`, and `max_completion_tokens`. Chunk calls run concurrently up to a
bounded cap (`adapter_options.batch_size`, or the configured
`ASR_WORKER_BATCH_SIZE` default, both `1..128`) and results are always
returned in request chunk order.

Request chunks must be ordered, non-overlapping, uniquely identified, and
valid 16 kHz mono 16-bit PCM WAV files whose duration matches the requested
`start`/`end` span. Empty transcript text is allowed and returned as `""`
without inventing segments.

Supported `options.adapter_options` keys:

| Option | Type / range | Meaning |
| --- | --- | --- |
| `batch_size` | integer `1..128` | Maximum number of concurrent chunk calls for this request. |
| `temperature` | number `0..2` | Forwarded to vLLM sampling temperature. A top-level `options.temperature` (`0..1`) overrides this value. |
| `prompt` | string, at most 4096 characters | Forwarded transcription prompt. A top-level `options.prompt` overrides this value. |
| `max_completion_tokens` | integer `1..32768` | Forwarded completion token cap. |

The worker advertises `prompt_support = true`. Top-level `options.prompt` and
`options.temperature` are merged into the per-request vLLM adapter options before
validation, taking precedence over matching keys in `options.adapter_options`.

Language hints and response language values accept canonical codes or known
language names (for example `en`, `English`, `fr`, `French`). Voxtral's
supported adapter languages are `de`, `en`, `es`, `fr`, `hi`, `it`, `nl`,
and `pt`; unsupported hints fail before transcription with non-retryable
`422` (`unsupported_language`). The worker maps the returned vLLM `language`
to a supported canonical code, falling back to the request hint when the
response does not identify a supported language.

Transcript text cleanup is deterministic: Unicode NFC normalization, removal
of `<|...|>` control tokens and `<asr_text>` markers, whitespace collapse, and
trimming. Empty or marker-only output becomes `""`.

## Health, supervision, and errors

`GET /health` checks the internal vLLM `/health` endpoint on every probe. If
vLLM is not ready or has stopped, the worker returns `503` with retryable
`unhealthy`; the entrypoint process supervisor also detects the exited vLLM
child, stops the worker API, logs `worker.child.failed`, and exits non-zero so
the supervisor can recreate the container. `SIGTERM`/`SIGINT` forwards to both
children and exits zero when shutdown is requested.

Errors use the shared normalized envelope:

```json
{
  "error": {
    "message": "chunk-000 is not a valid WAV file",
    "type": "worker_error",
    "code": "invalid_audio",
    "retryable": false
  }
}
```

Deterministic request/input and inference errors return `422` with
`retryable: false` (`invalid_request`, `invalid_audio`, `invalid_language`,
`unsupported_language`, `invalid_adapter_options`, `model_mismatch`,
`inference_invalid`). Missing or invalid tokens return `401` with
`retryable: false`. Runtime, out-of-memory, unhealthy, and startup failures
return `503` with `retryable: true` (`inference_failed`, `out_of_memory`,
`unhealthy`, `startup_failed`). An invalid snapshot fails startup with
`invalid_snapshot` (`retryable: false`).

## Manifest templates and GPU sizing

`config/models.example.toml` ships disabled templates for both models with
`adapter = "voxtral-vllm"`, declared languages
`["en", "es", "fr", "pt", "hi", "de", "nl", "it"]`, segments enabled, and
`chunk_max_seconds = 30`.

- `voxtral-mini-3b`: one GPU (`gpu_ids = [0]`), `tensor_parallel_size = 1`,
  `gpu_memory_utilization = 0.25`.
- `voxtral-small-24b`: fits on one H200 with `gpu_ids = [0]`,
  `tensor_parallel_size = 1`, and a suitable utilization fraction such as
  `0.55` (raise toward `0.7` if needed after checking free GPU memory). To
  span two GPUs instead, set `gpu_ids = [0, 1]`,
  `tensor_parallel_size = 2`, and a lower per-GPU fraction such as `0.35` to
  `0.45` so the total declared reservations on each GPU stay within `1.0`.

`chunk_max_seconds` trades segment granularity against model context and
latency: the 30-second default produces finer segments with more worker calls;
raising it (up to what the snapshot's `max_position_embeddings` supports) lets
Voxtral transcribe longer context per call with fewer segments, while also
raising the vLLM audio limits above and increasing per-chunk latency.

## Real-GPU offline acceptance check

The default test suite uses a loopback fake vLLM HTTP server and needs no GPU,
weights, or network. To accept a real worker on a GPU host, copy complete
Voxtral Mini 3B and Small 24B snapshots to the offline host and normalize a
sample WAV to 16 kHz mono 16-bit PCM:

```sh
ffmpeg -i sample.wav -ar 16000 -ac 1 -c:a pcm_s16le \
  /srv/asr/state/chunk-000.wav
```

Start the Mini 3B worker with no network (`--network none`), snapshot and
state mounted read-only, and the pinned image:

```sh
TOKEN='replace-with-internal-token'

docker run -d --rm --name worker-vllm-mini \
  --gpus '"device=0"' \
  --network none \
  -e ASR_WORKER_MODEL_ID=voxtral-mini-3b \
  -e ASR_WORKER_MODEL_PATH=/models/voxtral-mini-3b \
  -e ASR_WORKER_ADAPTER=voxtral-vllm \
  -e ASR_WORKER_INTERNAL_TOKEN="$TOKEN" \
  -e ASR_WORKER_GPU_MEMORY_UTILIZATION=0.25 \
  -v /srv/models/voxtral-mini-3b:/models/voxtral-mini-3b:ro \
  -v /srv/asr/state:/var/lib/asr:ro \
  -v "$PWD/scripts:/scripts:ro" \
  asr/worker-vllm:0.35.0
```

Run the acceptance check inside the container so it works with
`--network none`. It polls `/health` while vLLM cold-starts, verifies
`/capabilities`, posts one `/transcribe` request, checks `request_id`,
`model_id`, and chunk ordering, then prints the JSON response:

```sh
docker exec worker-vllm-mini python3 /scripts/check_worker_vllm.py \
  --base-url http://127.0.0.1:9002 \
  --token "$TOKEN" \
  --model-id voxtral-mini-3b \
  --model-path /models/voxtral-mini-3b \
  --chunk-path /var/lib/asr/chunk-000.wav \
  --start 0 --end 5.0 \
  --wait-seconds 300 \
  --timeout 300
```

Repeat with the Small 24B snapshot on one H200:

```sh
docker run -d --rm --name worker-vllm-small \
  --gpus '"device=0"' \
  --network none \
  -e ASR_WORKER_MODEL_ID=voxtral-small-24b \
  -e ASR_WORKER_MODEL_PATH=/models/voxtral-small-24b \
  -e ASR_WORKER_ADAPTER=voxtral-vllm \
  -e ASR_WORKER_INTERNAL_TOKEN="$TOKEN" \
  -e ASR_WORKER_GPU_MEMORY_UTILIZATION=0.55 \
  -v /srv/models/voxtral-small-24b:/models/voxtral-small-24b:ro \
  -v /srv/asr/state:/var/lib/asr:ro \
  -v "$PWD/scripts:/scripts:ro" \
  asr/worker-vllm:0.35.0

docker exec worker-vllm-small python3 /scripts/check_worker_vllm.py \
  --base-url http://127.0.0.1:9002 \
  --token "$TOKEN" \
  --model-id voxtral-small-24b \
  --model-path /models/voxtral-small-24b \
  --chunk-path /var/lib/asr/chunk-000.wav \
  --start 0 --end 5.0 \
  --wait-seconds 300 \
  --timeout 300
```

For two-GPU tensor-parallel acceptance of Small 24B, use
`--gpus '"device=0,1"'`, `-e ASR_WORKER_TENSOR_PARALLEL_SIZE=2`, and a lower
`ASR_WORKER_GPU_MEMORY_UTILIZATION` (for example `0.4`). Use
`--language fr` (or another supported hint) and `--adapter-options` JSON to
exercise language hints and forwarded decoding options, and verify startup
logs show `worker.startup.loaded` and `/health` becomes `200`.
