# worker-qwen-hf: fihrIA-ASR and MoulSot

`worker-qwen-hf` is the offline GPU worker for `fihria` (fihrIA-ASR 0.6B and
1.7B) and `moulsot` (MoulSot v0.3). It serves the internal worker contract
(`/health`, `/capabilities`, `/transcribe`) using `qwen-asr==0.0.6` and
Transformers `4.57.6`'s Transformers backend. vLLM is intentionally not
installed.

## Image

The image is defined in `docker/worker-qwen-hf.Dockerfile`:

- Python 3.12 on a pinned `python:3.12-slim-bookworm` base.
- Pinned `torch==2.9.1+cu130` (CUDA 13.x wheels), `qwen-asr==0.0.6`,
  `transformers==4.57.6`, FastAPI, Pydantic, and Uvicorn. The build asserts
  those versions, imports the runtime, and verifies that `vllm` is absent.
- `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `HF_HUB_DISABLE_TELEMETRY=1`, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`,
  `HF_DATASETS_OFFLINE=1`, and `DO_NOT_TRACK=1` are set in the image and
  forced again by the runtime before loading models. All downloads use
  `local_files_only=True`; the worker never attempts runtime downloads.
- Runs as non-root user `worker` (UID 10001). Model snapshots and request
  state are mounted read-only.

Build from the repository root:

```sh
docker build -f docker/worker-qwen-hf.Dockerfile -t asr/worker-qwen-hf:0.1.0 .
```

## Configuration

Required settings can be supplied as environment variables or CLI flags (CLI
flags override the environment; `--token` overrides
`ASR_WORKER_INTERNAL_TOKEN`):

| Setting | Environment variable | CLI flag | Default |
| --- | --- | --- | --- |
| Model ID | `ASR_WORKER_MODEL_ID` | `--model-id` | required |
| Snapshot path (absolute inside container) | `ASR_WORKER_MODEL_PATH` | `--model-path` | required |
| Adapter (`fihria` or `moulsot`) | `ASR_WORKER_ADAPTER` | `--adapter` | required |
| Internal bearer token | `ASR_WORKER_INTERNAL_TOKEN` | `--token` | required |
| GPU index | `ASR_WORKER_GPU_ID` | `--gpu-id` | `0` |
| PyTorch per-process GPU memory fraction | `ASR_WORKER_GPU_MEMORY_UTILIZATION` | `--gpu-memory-utilization` | `0.9` |
| Default chunk batch size | `ASR_WORKER_BATCH_SIZE` | `--batch-size` | `8` |
| Listen host | `ASR_WORKER_HOST` | `--host` | `0.0.0.0` |
| Listen port | `ASR_WORKER_PORT` | `--port` | `9002` |
| Worker ID used in logs | `ASR_WORKER_ID` | `--worker-id` | `worker-qwen-hf` |
| Log level | `ASR_WORKER_LOG_LEVEL` | `--log-level` | `INFO` |

Logs are structured JSON on stdout and include `worker_id`, `model_id`, and
`request_id` (taken from the request body, or from the `X-Request-ID` header
for early auth/validation failures). Audio bytes, transcript text, and the
internal token are never logged by default.

## Startup snapshot validation

Before loading weights, startup validates the selected adapter's snapshot
directory in read-only mode and fails clearly (`invalid_snapshot`) if
anything is missing, unreadable, or malformed.

Both adapters require `config.json`, `generation_config.json`,
`preprocessor_config.json`, `tokenizer_config.json`, `tokenizer.json`,
`vocab.json`, `merges.txt`, `special_tokens_map.json`, and
`chat_template.json`. `moulsot` additionally requires `added_tokens.json`.
Validation checks that the config is a `qwen3_asr` /
`Qwen3ASRForConditionalGeneration` configuration declaring BF16, that JSON
artifacts have the expected object shapes and non-empty vocab/merges, that
the tokenizer defines an end-of-turn EOS token id, and that weights are BF16
`safetensors` files with valid headers and offsets. If both a direct
`model.safetensors` and a sharded `model.safetensors.index.json` exist, the
direct file is preferred, matching Transformers' local loading order.

After validation, the worker selects the assigned GPU, calls
`torch.cuda.set_per_process_memory_fraction(fraction, gpu_id)`, and loads the
snapshot in BF16 with `local_files_only=True` via `AutoProcessor` and
`AutoModel` (`device_map="cuda:<gpu_id>"`). Runtime/load failures at startup
are returned and logged as retryable `startup_failed` errors.

## Adapters and options

Both adapters use the same batching, parsing, language mapping, and text
cleanup code:

- Request chunks must be ordered, non-overlapping, uniquely identified, and
  valid 16 kHz mono 16-bit PCM WAV files whose duration matches the requested
  `start`/`end` span.
- Chunks are transcribed in request order in batches of
  `adapter_options.batch_size` or the configured default batch size.
- EOS is taken from the loaded tokenizer's own EOS token id (resolved from the
  snapshot tokenizer at startup), never hardcoded Qwen2 EOS ids. Batched
  generation passes the explicit EOS, disables sampling, and slices off prompt
  tokens.
- `max_new_tokens` is derived per chunk from its duration unless overridden:
  `ceil(duration * max_new_tokens_per_second) + 16`, clamped to `32..512`.
- Output parsing strips prompt/marker tokens, handles `language <Name>` output
  with or without `<asr_text>`, maps `Darija` to canonical `ary`, normalizes
  text to NFC with collapsed whitespace, and returns clean chunk text.

Supported `options.adapter_options` keys:

| Option | Type / range | Meaning |
| --- | --- | --- |
| `batch_size` | integer `1..128` | Override the configured batch size for this request. |
| `max_new_tokens` | integer `1..4096` | Fixed generation budget for every chunk instead of the duration-derived value. |
| `max_new_tokens_per_second` | number `> 0`, `<= 100` | Change the duration-to-token estimate (default `10.0`). |

Language hints accept canonical codes or known language names. `ary` /
`Darija` maps to `ary`; `fihria` never forces a language by default and maps
`ary`/`Darija` to an unforced request with `ary` fallback. `moulsot` forces
`Arabic` by default with `ar` fallback, and leaves an explicit `ary` hint
unforced. Other supported Qwen3-ASR language codes are mapped to their
qwen-asr display names; unknown or unsupported hints fail with a
non-retryable `422`.

## Error envelope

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
`inference_invalid`). Missing/invalid tokens return `401` with
`retryable: false`. Runtime, out-of-memory, and startup cold-start failures
return `503` with `retryable: true` (`inference_failed`, `out_of_memory`,
`startup_failed`). An invalid snapshot fails startup with
`invalid_snapshot` (`retryable: false`).

## Real-GPU offline acceptance check

The default test suite mocks the qwen-asr runtime boundary and needs no GPU,
weights, or network. To accept a real worker on a GPU host with local
snapshots, prepare a complete snapshot directory on a connected machine,
copy it to the offline host, and normalize a sample WAV to 16 kHz mono 16-bit
PCM:

```sh
ffmpeg -i sample.wav -ar 16000 -ac 1 -c:a pcm_s16le \
  /srv/asr/state/chunk-000.wav
```

Start the worker with no network (`--network none`), the snapshot and state
mounted read-only, and the runtime pins from the image:

```sh
TOKEN='replace-with-internal-token'

docker run -d --rm --name worker-qwen-hf \
  --gpus '"device=0"' \
  --network none \
  -e ASR_WORKER_MODEL_ID=fihria-asr-0.6b \
  -e ASR_WORKER_MODEL_PATH=/models/fihria-asr-0.6b \
  -e ASR_WORKER_ADAPTER=fihria \
  -e ASR_WORKER_INTERNAL_TOKEN="$TOKEN" \
  -e ASR_WORKER_GPU_ID=0 \
  -v /srv/models/fihria-asr-0.6b:/models/fihria-asr-0.6b:ro \
  -v /srv/asr/state:/var/lib/asr:ro \
  -v "$PWD/scripts:/scripts:ro" \
  asr-worker-qwen-hf:local
```

Wait for startup to log `worker.startup.loaded` (or let the check script poll
`/health` with `--wait-seconds`), then run the acceptance check inside the
container so it works even with `--network none`:

```sh
docker exec worker-qwen-hf python /scripts/check_worker_qwen_hf.py \
  --base-url http://127.0.0.1:9002 \
  --token "$TOKEN" \
  --model-id fihria-asr-0.6b \
  --model-path /models/fihria-asr-0.6b \
  --chunk-path /var/lib/asr/chunk-000.wav \
  --start 0 --end 5.0 \
  --wait-seconds 300
```

The script checks `/health` and `/capabilities`, posts one `/transcribe`
request to the running worker, verifies `request_id`, `model_id`, and chunk ID
ordering in the response, and prints the JSON response. Repeat with the
`fihria-asr-1.7b` snapshot or `moulsot-0.3` (`ASR_WORKER_ADAPTER=moulsot` and
the local MoulSot v0.3 snapshot). Use `--language ary`, `--adapter-options`,
`--chunk-id`, and `--timeout` as needed to exercise language hints, batching,
or larger chunks.
