# worker-transformers5: Voxtral Realtime and generic Hugging Face models

`worker-transformers5` is an offline GPU worker for the Voxtral Realtime 4B
family (`adapter = "voxtral-realtime"`) and supported Hugging Face ASR
snapshots (`adapter = "hf-generic"`). It serves the internal worker contract
(`/health`, `/capabilities`, `/transcribe`) in request/response batch mode.
Worker-native streaming audio, WebSockets, and `/v1/realtime` are a later phase
and are not advertised or implemented by this image; the gateway still serves
gateway-buffered pseudo-streaming via the batch contract described in
[`docs/streaming.md`](streaming.md).

## Image

The image is defined in `docker/worker-transformers5.Dockerfile`:

- Python 3.12 on a pinned `python:3.12-slim-bookworm` base.
- Pinned build tooling (`pip==26.3.1`, `setuptools==84.2.1`,
  `wheel==0.48.0`) and pinned runtime packages `torch==2.9.1+cu130`
  (CUDA 13.x wheels), `transformers==5.27.1`,
  `mistral-common[audio]==1.13.1`, `accelerate==1.16.0`,
  `fastapi==0.168.4`, `pydantic==2.14.4`, `uvicorn[standard]==0.58.0`, and
  `numpy==2.3.5`. The build asserts the exact installed versions of every
  pinned package, imports `VoxtralRealtimeForConditionalGeneration` and the
  worker app, and verifies that `vllm` is absent.
- `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`,
  `HF_HUB_DISABLE_TELEMETRY=1`, `HF_HUB_DISABLE_IMPLICIT_TOKEN=1`,
  `HF_DATASETS_OFFLINE=1`, and `DO_NOT_TRACK=1` are set in the image and
  forced again by the runtime before loading models. Snapshots load with
  `local_files_only=True`; the worker never attempts runtime downloads.
- Runs as non-root user `worker` (UID 10001). Model snapshots and request
  state are mounted read-only.

Build from the repository root:

```sh
docker build -f docker/worker-transformers5.Dockerfile -t asr/worker-transformers5:0.1.0 .
```

## Configuration

Required settings can be supplied as environment variables or CLI flags (CLI
flags override the environment; `--token` overrides
`ASR_WORKER_INTERNAL_TOKEN`):

| Setting | Environment variable | CLI flag | Default |
| --- | --- | --- | --- |
| Model ID | `ASR_WORKER_MODEL_ID` | `--model-id` | required |
| Snapshot path (absolute inside container) | `ASR_WORKER_MODEL_PATH` | `--model-path` | required |
| Adapter (`voxtral-realtime` or `hf-generic`) | `ASR_WORKER_ADAPTER` | `--adapter` | required |
| Internal bearer token | `ASR_WORKER_INTERNAL_TOKEN` | `--token` | required |
| GPU index | `ASR_WORKER_GPU_ID` | `--gpu-id` | `0` |
| PyTorch per-process GPU memory fraction | `ASR_WORKER_GPU_MEMORY_UTILIZATION` | `--gpu-memory-utilization` | `0.9` |
| Default chunk batch size | `ASR_WORKER_BATCH_SIZE` | `--batch-size` | `8` |
| Maximum chunk duration (seconds) | `ASR_WORKER_CHUNK_MAX_SECONDS` | `--chunk-max-seconds` | `30` |
| Manifest adapter options JSON object | `ASR_WORKER_ADAPTER_OPTIONS` | `--adapter-options` | `{}` |
| Listen host | `ASR_WORKER_HOST` | `--host` | `0.0.0.0` |
| Listen port | `ASR_WORKER_PORT` | `--port` | `9002` |
| Worker ID used in logs | `ASR_WORKER_ID` | `--worker-id` | `worker-transformers5` |
| Log level | `ASR_WORKER_LOG_LEVEL` | `--log-level` | `INFO` |

`ASR_WORKER_ADAPTER_OPTIONS` is validated for the selected adapter before
startup. If the manifest declares `adapter_options.batch_size` and no explicit
`ASR_WORKER_BATCH_SIZE`/`--batch-size` is provided, it supplies the default
batch size. A blank JSON value means no options. Unknown options, wrong JSON
types, and values outside their ranges fail configuration parsing with an
actionable error naming `ASR_WORKER_ADAPTER_OPTIONS`.

## Startup snapshot validation

Before loading weights, startup validates the selected adapter's snapshot
directory in read-only mode and fails with `invalid_snapshot` (`422`,
non-retryable) if anything required is missing, unreadable, or malformed.

### `voxtral-realtime`

Required files are `config.json`, `params.json`, `tekken.json`, and BF16
`safetensors` weights (`model.safetensors` or a sharded
`model.safetensors.index.json` with all referenced shards). Optional
`generation_config.json` and `processor_config.json` are validated when
present.

Validation checks:

- `config.json` identifies `model_type = "voxtral_realtime"` with
  `architectures` containing `VoxtralRealtimeForConditionalGeneration`,
  declares `bfloat16`/`bf16` (`dtype` or `torch_dtype`), and has
  `text_config` and `audio_config` objects with a positive `vocab_size` when
  declared.
- `params.json` declares a positive `vocab_size` and `model_max_length` (or
  `max_model_length`).
- `tekken.json` has non-empty `vocab`, a `config` object, an `audio` object
  with `sampling_rate = 16000`, and consistent audio encoding metadata when
  present (`num_mel_bins = 128`, `hop_length = 160`, `window_size = 400`).
- When present, `processor_config.json` declares
  `processor_class = "VoxtralRealtimeProcessor"` with a
  `feature_extractor` using 16 kHz audio (`sampling_rate = 16000`,
  `feature_size = 128`, `hop_length = 160`, `win_length = 400`).
- Weights are valid `safetensors` headers containing BF16 tensors with
  in-bounds offsets. Direct `model.safetensors` takes precedence over a
  sharded index, matching Transformers' local loading order.
- `auto_map` is rejected unconditionally; the Voxtral adapter only loads
  built-in Transformers classes.

Both the multilingual `mistralai/Voxtral-Mini-4B-Realtime-2602` snapshot and
the Arabic fine-tune snapshot validate with the same rules. Extra files such
as an Arabic `normalization.py` are ignored; no remote code is fetched.

### `hf-generic`

Required files are `config.json`, at least one of `tokenizer.json`,
`tokenizer_config.json`, `processor_config.json`, or
`preprocessor_config.json`, and `safetensors` weights in BF16, F16, or F32.
Optional known JSON artifacts (`generation_config.json`, `vocab.json`,
`special_tokens_map.json`, `added_tokens.json`, `chat_template.json`, and
`merges.txt`) are validated when present.

Supported architectures are:

| `architectures` entry | `model_type` | Task |
| --- | --- | --- |
| `WhisperForConditionalGeneration` | `whisper` | `seq2seq` |
| `Speech2TextForConditionalGeneration` | `speech_to_text` | `seq2seq` |
| `Wav2Vec2ForCTC` | `wav2vec2` | `ctc` |
| `Wav2Vec2ConformerForCTC` | `wav2vec2-conformer` | `ctc` |
| `HubertForCTC` | `hubert` | `ctc` |
| `WavLMForCTC` | `wavlm` | `ctc` |
| `UniSpeechForCTC` | `unispeech` | `ctc` |

Every declared architecture must be supported, the first architecture's
`model_type` must match, and `adapter_options.model_task` (`auto`, `seq2seq`,
or `ctc`) must agree with the architecture family when set. Unknown
architectures fail at startup with a message listing the supported
architectures. Processor configs must use the normalized 16 kHz sampling rate.

`auto_map` (custom code) is rejected unless
`adapter_options.trust_local_code = true` is set explicitly in the manifest.
Even with that opt-in, every `auto_map` target must be a local
`module.Class` whose `.py` module or package exists inside the snapshot
directory; URLs, `--` remote references, paths that escape the snapshot, and
missing files are rejected. Remote code is never downloaded. The opt-in is
passed to `AutoProcessor.from_pretrained` and the model loader as
`trust_remote_code=True` together with `local_files_only=True`.

### Loading

After validation, the worker selects the configured GPU, calls
`torch.cuda.set_device(gpu_id)` and
`torch.cuda.set_per_process_memory_fraction(utilization, gpu_id)`, and loads
components locally:

- Processors load with `AutoProcessor.from_pretrained(path,
  local_files_only=True, trust_remote_code=<opt-in>)`.
- `voxtral-realtime` loads
  `VoxtralRealtimeForConditionalGeneration.from_pretrained` in BF16 with
  `device_map="cuda:<gpu_id>"` and `use_safetensors=True`.
- `hf-generic` loads `AutoModelForSpeechSeq2Seq` or `AutoModelForCTC` with the
  validated dtype and, when configured, `attn_implementation`.

Load failures during startup, including unavailable CUDA or an out-of-range
GPU index, abort startup and are logged as `worker.startup.failed` with
`error_code: "startup_failed"` and `error_type: "worker_error"`. Callers
receive a sanitized retryable `startup_failed` (`503`) without raw runtime
exception details.

## Adapters and chunk handling

Request chunks must be ordered, non-overlapping, uniquely identified, and
valid 16 kHz mono 16-bit PCM WAV files whose duration matches the requested
`start`/`end` span. Every chunk must fit within the configured
`chunk_max_seconds` cap (`chunk.end - chunk.start`); longer chunks are
rejected with `422 invalid_request`. Results preserve request order and IDs;
empty text is allowed. An initial language hint is normalized to a canonical
code (`Darija`/`Moroccan Arabic` -> `ary`) and reported on results when valid.

Common manifest and per-request `adapter_options`:

| Option | Type / range | Meaning |
| --- | --- | --- |
| `batch_size` | integer `1..128` | Chunks per generation call. Manifest/config default applies when omitted. |
| `max_new_tokens` | integer `1..4096` | Fixed generation budget instead of the duration-derived value. |
| `max_new_tokens_per_second` | number `> 0`, `<= 100` | Token estimate rate (default `12.5`). |

When `max_new_tokens` is not set, each chunk gets
`ceil(duration * rate) + 32`, clamped to `32..1024`; request options override
manifest options, which override defaults.

Additional `hf-generic` manifest-only options:

| Option | Type / values | Default | Meaning |
| --- | --- | --- | --- |
| `dtype` | `bfloat16`, `float16`, `float32` | `bfloat16` | Loaded model dtype. |
| `model_task` | `auto`, `seq2seq`, `ctc` | `auto` | Must agree with the declared architecture. |
| `model_attn_implementation` | `eager`, `sdpa`, `flash_attention_2` | unset | Passed as `attn_implementation` when set. |
| `processor_sampling_rate` | `16000` | `16000` | Normalized worker audio rate; other values are rejected. |
| `processor_padding` | boolean | `true` | Padding passed for generic processors; Whisper uses `max_length`. |
| `language_mode` | `prompt`, `none` | `prompt` | Whether a language is passed to Whisper generation. |
| `default_language` | language code/name | unset | Used when no hint is given and `language_mode = "prompt"`; disallowed with `none`. |
| `supported_languages` | list of language codes/names | unrestricted | Rejects other language hints with `422 unsupported_language`. |
| `trust_local_code` | boolean | `false` | Explicit opt-in for audited local `auto_map` custom code. |

Language behavior:

- `voxtral-realtime` validates the hint and echoes it as result language
  metadata; the offline Realtime processor call does not take a language
  prompt.
- `hf-generic` restricts hints to `supported_languages` when declared. With
  `language_mode = "prompt"`, Whisper receives the hint or
  `default_language` as the generation `language`; other seq2seq/CTC models do
  not receive language prompts. With `language_mode = "none"`, no language is
  prompted and the validated hint is only reported as metadata.

Output text is normalized deterministically: Unicode NFC, removal of
`<|...|>` prompt tokens and `<asr_text>`, stripping leading `lang:xx`
prefixes, and collapsing whitespace.

## Error envelope and classification

Errors use the shared normalized envelope:

```json
{
  "error": {
    "message": "snapshot file 'tekken.json' is missing or not a regular readable file",
    "type": "worker_error",
    "code": "invalid_snapshot",
    "retryable": false
  }
}
```

Deterministic request/input and inference failures return `422` with
`retryable: false` (`invalid_request`, `invalid_audio`, `invalid_language`,
`unsupported_language`, `invalid_adapter_options`, `model_mismatch`,
`inference_invalid`). Missing or invalid tokens return `401` with
`retryable: false`. Runtime/load failures and out-of-memory conditions return
`503` with `retryable: true` (`inference_failed`, `out_of_memory`,
`startup_failed`). A `ValueError`/`TypeError` raised by the inference runtime
is classified as deterministic `422 inference_invalid`; `MemoryError`,
`OutOfMemoryError` subclasses, and CUDA OOMs map to `503 out_of_memory`;
other runtime exceptions map to retryable `503 inference_failed`. Raw audio,
transcript text, and runtime exception details are not exposed in error
messages.

## Logs

Structured JSON logs go to stdout and include `component:
"worker-transformers5"`, `worker_id`, `model_id`, and `request_id` (from the
request body, or the `X-Request-ID` header for early auth/validation
failures), plus `method`, `path`, `status_code`, `duration_ms`, `error_code`,
`error_type`, and `chunk_count` where applicable. Startup logs record
`worker.startup.loaded` or the validation/load failure. Audio bytes,
transcript text, and the internal bearer token are never logged by default.

## Manifest templates

`config/models.example.toml` ships disabled templates:

- `voxtral-realtime-4b` and `voxtral-realtime-4b-arabic` use
  `adapter = "voxtral-realtime"`, `chunk_max_seconds = 30`, segments enabled,
  language lists covering the model family's multilingual set (including
  `ar`), and no streaming capability. They are `<model_id>` entries whose
  snapshot path is mounted read-only when enabled.
- A generic model can be onboarded by adding a manifest entry with
  `adapter = "hf-generic"`, its local snapshot `path`, declared languages,
  `capabilities`, and any validated generic `adapter_options` above — no new
  runtime image or gateway code is required.

The supervisor image map in `config/supervisor.example.toml` binds both
`voxtral-realtime` and `hf-generic` to `asr/worker-transformers5:0.1.0`.

## Real-GPU offline acceptance check

The default test suite mocks the Transformers processor/model boundary and
uses generated snapshot metadata and WAV fixtures; it needs no GPU, weights,
or network. To accept a real worker on an offline GPU host, stage complete
local snapshots there first. While on a connected staging machine (or before
disabling network on the worker host), download the local snapshot files with
the built image and its `huggingface_hub` dependency:

```sh
mkdir -p /srv/models/voxtral-realtime-4b /srv/models/whisper-tiny

docker run --rm --user 0 \
  -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 \
  -v /srv/models/voxtral-realtime-4b:/snapshot \
  --entrypoint python asr/worker-transformers5:0.1.0 \
  -c 'from huggingface_hub import snapshot_download; snapshot_download("mistralai/Voxtral-Mini-4B-Realtime-2602", local_dir="/snapshot")'

docker run --rm --user 0 \
  -e HF_HUB_OFFLINE=0 -e TRANSFORMERS_OFFLINE=0 \
  -v /srv/models/whisper-tiny:/snapshot \
  --entrypoint python asr/worker-transformers5:0.1.0 \
  -c 'from huggingface_hub import snapshot_download; snapshot_download("openai/whisper-tiny", local_dir="/snapshot")'
```

Populate `/srv/models/voxtral-realtime-4b-arabic` the same way from the Arabic
fine-tune snapshot. Copy those directories to the offline GPU host if staging
happened elsewhere. Normalize a sample WAV to 16 kHz mono 16-bit PCM:

```sh
ffmpeg -i sample.wav -ar 16000 -ac 1 -c:a pcm_s16le \
  /srv/asr/state/chunk-000.wav
```

Start the multilingual Voxtral worker with no network (`--network none`),
snapshots and state mounted read-only, and the pinned image:

```sh
TOKEN='replace-with-internal-token'

docker run -d --rm --name worker-transformers5 \
  --gpus '"device=0"' \
  --network none \
  -e ASR_WORKER_MODEL_ID=voxtral-realtime-4b \
  -e ASR_WORKER_MODEL_PATH=/models/voxtral-realtime-4b \
  -e ASR_WORKER_ADAPTER=voxtral-realtime \
  -e ASR_WORKER_INTERNAL_TOKEN="$TOKEN" \
  -e ASR_WORKER_GPU_MEMORY_UTILIZATION=0.30 \
  -v /srv/models/voxtral-realtime-4b:/models/voxtral-realtime-4b:ro \
  -v /srv/asr/state:/var/lib/asr:ro \
  -v "$PWD/scripts:/scripts:ro" \
  asr/worker-transformers5:0.1.0
```

Let startup finish (the check script polls `/health` with `--wait-seconds`),
then run the acceptance check inside the container so it works with
`--network none`:

```sh
docker exec worker-transformers5 python3 /scripts/check_worker_transformers5.py \
  --base-url http://127.0.0.1:9002 \
  --token "$TOKEN" \
  --model-id voxtral-realtime-4b \
  --model-path /models/voxtral-realtime-4b \
  --chunk-path /var/lib/asr/chunk-000.wav \
  --start 0 --end 5.0 \
  --wait-seconds 300
```

The script verifies `/health`, `/capabilities` (`worker: "transformers5"`),
and one `/transcribe` request, checking `request_id`, `model_id`, and chunk
ID ordering in the response before printing it. It retries `/health` only for
cold-start/network failures or retryable health responses, and fails fast on
auth errors, invalid JSON, or non-object responses.

Repeat with the Arabic fine-tune snapshot:

```sh
docker rm -f worker-transformers5

docker run -d --rm --name worker-transformers5-arabic \
  --gpus '"device=0"' \
  --network none \
  -e ASR_WORKER_MODEL_ID=voxtral-realtime-4b-arabic \
  -e ASR_WORKER_MODEL_PATH=/models/voxtral-realtime-4b-arabic \
  -e ASR_WORKER_ADAPTER=voxtral-realtime \
  -e ASR_WORKER_INTERNAL_TOKEN="$TOKEN" \
  -e ASR_WORKER_GPU_MEMORY_UTILIZATION=0.30 \
  -v /srv/models/voxtral-realtime-4b-arabic:/models/voxtral-realtime-4b-arabic:ro \
  -v /srv/asr/state:/var/lib/asr:ro \
  -v "$PWD/scripts:/scripts:ro" \
  asr/worker-transformers5:0.1.0

docker exec worker-transformers5-arabic python3 /scripts/check_worker_transformers5.py \
  --base-url http://127.0.0.1:9002 \
  --token "$TOKEN" \
  --model-id voxtral-realtime-4b-arabic \
  --model-path /models/voxtral-realtime-4b-arabic \
  --chunk-path /var/lib/asr/chunk-000.wav \
  --start 0 --end 5.0 \
  --language ar \
  --wait-seconds 300
```

Finally verify the generic adapter with the staged small Whisper snapshot
(`openai/whisper-tiny` above) in the same image. Start the worker fully offline
with `hf-generic` adapter options passed as JSON through
`ASR_WORKER_ADAPTER_OPTIONS`:

```sh
docker rm -f worker-transformers5-arabic

docker run -d --rm --name worker-transformers5-whisper \
  --gpus '"device=0"' \
  --network none \
  -e ASR_WORKER_MODEL_ID=whisper-tiny \
  -e ASR_WORKER_MODEL_PATH=/models/whisper-tiny \
  -e ASR_WORKER_ADAPTER=hf-generic \
  -e ASR_WORKER_ADAPTER_OPTIONS='{"dtype":"float16","language_mode":"prompt","default_language":"en","supported_languages":["en"]}' \
  -e ASR_WORKER_INTERNAL_TOKEN="$TOKEN" \
  -e ASR_WORKER_GPU_MEMORY_UTILIZATION=0.10 \
  -v /srv/models/whisper-tiny:/models/whisper-tiny:ro \
  -v /srv/asr/state:/var/lib/asr:ro \
  -v "$PWD/scripts:/scripts:ro" \
  asr/worker-transformers5:0.1.0

docker exec worker-transformers5-whisper python3 /scripts/check_worker_transformers5.py \
  --base-url http://127.0.0.1:9002 \
  --token "$TOKEN" \
  --model-id whisper-tiny \
  --model-path /models/whisper-tiny \
  --chunk-path /var/lib/asr/chunk-000.wav \
  --start 0 --end 5.0 \
  --language en \
  --wait-seconds 300
```

For a CTC snapshot such as a small `Wav2Vec2ForCTC` or `HubertForCTC` local
checkpoint, stage it the same way, mount it at `/models/<model>`, set
`ASR_WORKER_ADAPTER=hf-generic` with `"model_task":"auto"` (or `"ctc"`) in
`ASR_WORKER_ADAPTER_OPTIONS`, and run the check script with that model
ID/path; CTC models do not receive language prompts. To exercise local custom
code, add audited `.py` files under the snapshot, set `"trust_local_code": true`
in manifest `adapter_options`, and remember that `auto_map` is only honored for
local files inside the mounted snapshot; remote code is never fetched.
