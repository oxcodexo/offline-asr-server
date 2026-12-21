# Offline Pluggable Speech-to-Text Server — Spec

Status: ready-for-agent

## Problem Statement

External applications need a speech-to-text service that runs entirely on an air-gapped Ubuntu machine with two NVIDIA H200 GPUs. The service must expose stable HTTP APIs so client applications do not need to know which model, runtime, or GPU is doing the work.

The models we need are open-weight speech recognition models with different runtimes, tokenizers, and output formats: fihrIA-ASR (0.6B and 1.7B, Moroccan Darija), MoulSot v0.3 (Moroccan Darija), and the Voxtral family (Mini 3B, Small 24B, Realtime 4B, and the Arabic Realtime fine-tune). More models will be added over time. Adding or swapping a model must be a configuration change driven by a local filesystem path, not a rewrite of the gateway.

Because the target machine has no internet access at runtime, the whole solution — gateway, orchestration, runtime images, example configuration, operational scripts, and tests — must be built and packaged from this repository into an offline bundle that can be moved to the target machine. Model weights stay outside the repository and are supplied by path on the target host. The target already has Docker, the NVIDIA driver, and the NVIDIA Container Toolkit installed; the deliverable must verify that environment before starting.

## Solution

A single-host Docker Compose deployment with three roles:

- A public **gateway** that exposes a hybrid HTTP API: OpenAI-compatible file transcription plus native asynchronous jobs, model discovery, and a small admin API. It owns authentication, validation, audio normalization, voice-activity-based chunking, queues, job state, timestamp stitching, response formatting, retention, and metrics. It never has Docker access.
- A private **supervisor** that owns Docker access and the lifecycle of per-model **workers**: on-demand start, preload, idle unload, health checking, orphan cleanup, and GPU capacity validation.
- Per-model **workers** built from runtime-specific images: one stack for the Qwen3-ASR family (fihrIA-ASR and MoulSot), one for vLLM-served Voxtral models (Mini 3B, Small 24B), and one for Transformers 5 models (Voxtral Realtime offline batch and a generic Hugging Face fallback). Workers load complete Hugging Face snapshot directories from read-only local paths with offline environment variables set. They are never reachable from outside the host.

Models are declared in a single manifest. Each entry binds a public model ID to an adapter, a local weight directory, a GPU placement and memory reservation, and optional lifecycle and capability settings. Config changes require a restart; there is no runtime model registry.

All transcription requests follow the same pipeline: validate and store the upload, normalize it to 16 kHz mono WAV, run Silero VAD on CPU, group speech into chunks at silence boundaries, schedule chunks through a per-model, two-class queue (interactive synchronous requests before queued asynchronous chunks), ensure the worker is running, send the chunk list to the worker over a private HTTP contract, and stitch chunk transcripts into timestamped segments. Temporary audio is deleted when a job reaches a terminal state; job metadata and transcripts are retained for seven days by default.

An offline bundle builder produces pinned runtime images and deployment artifacts. On the target host, an offline bootstrap preflight validates driver, Docker, GPU, disk, ports, and model paths, then a smoke script verifies every enabled model with real weights.

## User Stories

1. As a client application developer, I want to send an audio file to an OpenAI-compatible transcription endpoint, so that existing OpenAI SDK clients work by changing only the base URL and API key.
2. As a client application developer, I want to request `json`, `text`, `verbose_json`, `srt`, or `vtt` response formats, so that I can use plain transcripts, structured segments, or subtitle files without post-processing audio myself.
3. As a client application developer, I want `verbose_json` responses to contain language, duration, and segment-level timestamps, so that downstream interfaces can align text with audio time.
4. As a client application developer, I want short clips to be transcribed synchronously, so that interactive workloads receive a result in one request.
5. As a client application developer, I want long recordings to be submitted as asynchronous jobs with polling, so that multi-hour audio does not hold HTTP connections open.
6. As a client application developer, I want to cancel a queued or running job, so that abandoned or mistaken requests stop consuming GPU time.
7. As a client application developer, I want to delete a job record, so that I can remove results I no longer need before automatic expiry.
8. As a client application developer, I want to submit audio as multipart upload, base64 JSON for small clips, or an allowlisted internal URL, so that my application can use whichever input method fits its architecture.
9. As a client application developer, I want common audio formats (WAV, MP3, M4A, OGG/Opus, WebM, FLAC) to be accepted and normalized by the server, so that clients do not need to convert audio themselves.
10. As a client application developer, I want clear HTTP errors for oversized uploads, overlong audio, unsupported formats, unknown models, and unsupported options, so that I can handle failures programmatically.
11. As a client application developer, I want synchronous requests longer than the sync limit to receive a clear error pointing to the async jobs endpoint, so that OpenAI compatibility stays predictable and long audio is handled correctly.
12. As a client application developer, I want to list available models with their capabilities and languages, so that I can choose the right model and avoid unsupported requests before uploading audio.
13. As a client application developer, I want to select a model by manifest-defined ID or alias, so that model versions can change behind a stable public name.
14. As a client application developer, I want to send an optional language hint and receive the detected or used language, so that I can control or inspect language handling.
15. As a client application developer, I want requests for unsupported capabilities (word timestamps, diarization, translation, unsupported language) to fail fast before a model worker starts, so that I get deterministic errors instead of partial or invented output.
16. As a client application developer, I want model-specific advanced options under a namespaced `adapter_options` field, so that runtime-specific controls remain possible without destabilizing the shared schema.
17. As a client application developer, I want all jobs to be scoped to my API key, so that another application cannot read, cancel, or delete my transcriptions.
18. As an external application, I want asynchronous job submission to return immediately with a job identifier and polling endpoint, so that I can track progress without blocking a worker request.
19. As an external application, I want temporary audio deleted as soon as a job finishes or fails, so that sensitive recordings are not retained on disk after processing.
20. As a privacy-conscious operator, I want job metadata and transcripts to expire after a configurable retention period (seven days by default), so that storage does not grow without bound.
21. As an API consumer, I want failed infrastructure work (for example a worker cold-start failure) to be retried once automatically, while deterministic model or validation errors are not retried, so that transient failures self-heal without hiding real errors.
22. As a platform operator, I want to declare models in one manifest with ID, aliases, adapter, local path, GPU IDs, memory reservation, tensor-parallel size, preload flag, idle TTL, chunk limit, languages, capabilities, and adapter-specific options, so that onboarding a model is configuration work.
23. As a platform operator, I want model paths to point at complete Hugging Face snapshot directories anywhere on the host and be bind-mounted read-only into workers, so that weights can live on whatever storage the offline machine provides.
24. As a platform operator, I want example model templates for fihrIA-ASR 0.6B and 1.7B, MoulSot v0.3, Voxtral Mini 3B, Voxtral Small 24B, Voxtral Realtime 4B, and Voxtral Realtime 4B Arabic, disabled until I set their paths, so that enabling a model is a short edit.
25. As a platform operator, I want invalid manifests to fail fast with actionable messages, so that misconfiguration is caught before requests arrive.
26. As a platform operator, I want GPU reservation sums validated per GPU (at most 1.0 across all enabled models unless explicitly overridden), so that any combination of enabled models can coexist without out-of-memory surprises.
27. As a platform operator, I want tensor-parallel models to reserve memory on every listed GPU, so that multi-GPU placement is accounted for correctly.
28. As a platform operator, I want models marked `preload` to start at boot and stay warm until manual unload or restart, and lazy models to start on first request and unload after an idle TTL, so that I can trade VRAM for cold-start latency per model.
29. As a platform operator, I want the supervisor to be the only container with Docker socket access, so that a compromise of the public gateway does not give Docker control over the host.
30. As a platform operator, I want workers to run only on a private network with an internal token, never published on host ports, so that the only public surface is the gateway.
31. As a platform operator, I want orphaned managed worker containers reaped and reconciled when the supervisor starts, so that crashed or restarted control-plane containers do not leak GPU memory.
32. As a platform operator, I want worker startup and health checks with configurable timeouts, so that a broken model fails clearly instead of hanging requests forever.
33. As a platform operator, I want the gateway to queue requests while a worker cold-starts, so that the first request after an idle unload still succeeds.
34. As a platform operator, I want synchronous requests to be prioritized ahead of queued asynchronous chunks for the same model, so that interactive transcription stays responsive while long jobs run.
35. As a platform operator, I want running chunks never to be preempted and chunk size bounded, so that sync wait time has a predictable upper bound.
36. As a platform operator, I want sync requests that wait too long to receive `503` with `Retry-After`, so that clients can back off rather than hang indefinitely.
37. As a platform operator, I want per-model worker concurrency to be configurable (default one), so that vLLM models can use continuous batching when throughput matters.
38. As a platform operator, I want one worker container per configured model, so that a failure or dependency conflict in one model runtime does not take down another model.
39. As a platform operator, I want separate runtime images for qwen-asr/Transformers 4, vLLM, and Transformers 5 stacks, so that incompatible pinned dependencies (qwen-asr 0.0.6, vLLM 0.35.0, Transformers 5.x) do not collide.
40. As a platform operator, I want four pinned images (gateway plus three worker runtimes) built and exported from a connected machine, so that the offline host needs no internet, package index, or registry access.
41. As a platform operator, I want Docker image tarballs, Compose configuration, example configs, and scripts collected into an offline bundle, so that one transfer carries everything needed to deploy the stack.
42. As a platform operator, I want model weights excluded from the repository and offline image bundle, so that the repository stays small and weights are managed separately on the target host.
43. As a platform operator, I want a preflight script that verifies Ubuntu host prerequisites, NVIDIA driver R580 or newer, Docker, Compose, NVIDIA runtime, GPU count, disk space, ports, manifest validity, and model paths, so that deployment problems are found before containers start.
44. As a platform operator, I want a load-images script that imports the bundled images and a startup command that brings up only the gateway and supervisor, so that deployment steps are simple and repeatable.
45. As a platform operator, I want an import/load script and restart policies so the stack comes back cleanly after host reboot, so that the service is operationally robust.
46. As a platform operator, I want structured JSON logs with request IDs, so that I can trace a request across gateway, supervisor, and worker logs.
47. As a platform operator, I want Prometheus metrics and separate live/readiness health endpoints on an internal ops port, so that monitoring can scrape the gateway without exposing operations endpoints publicly.
48. As an administrator, I want a separate admin key that gates model/worker state, queue depth, preload/unload actions, all jobs, and recent errors, so that operators can inspect and control the service without exposing admin actions to regular API keys.
49. As an administrator, I want admin endpoints disabled when no admin key is configured, so that there is no default privileged access.
50. As a security owner, I want API keys loaded from a secret configuration file with optional per-key allowed-model lists and rate limits, so that each external application can be constrained independently.
51. As a security owner, I want TLS termination to stay with an existing reverse proxy rather than inside the gateway, so that certificate management remains an infrastructure concern.
52. As a model owner, I want fihrIA-ASR 0.6B and 1.7B to run from local BF16 snapshot directories through qwen-asr's Transformers backend, with the custom Darija tokenizer, language-prefix parsing, and EOS quirk handled, so that Darija transcripts are accurate and do not trigger network access.
53. As a model owner, I want MoulSot v0.3 to run in the same qwen-hf worker image from a local snapshot directory, so that both Moroccan Darija models share one runtime image.
54. As a model owner, I want Voxtral Mini 3B and Small 24B to run in the vLLM worker image with the required Mistral tokenizer/config/load flags and raised audio limits, so that long chunks are transcribed efficiently.
55. As a model owner, I want Voxtral Realtime 4B and its Arabic fine-tune to run in offline batch mode from the Transformers 5 worker image using local snapshot directories, so that they are usable before the streaming phase.
56. As a model owner, I want a generic Hugging Face Transformers adapter in the Transformers 5 worker image, so that future compatible models can be added by manifest and adapter configuration without a new runtime image.
57. As a model owner, I want the gateway to produce segment timestamps for every model by transcribing VAD-aligned chunks and stitching offsets, so that no separate forced-aligner model is required for first release.
58. As a model owner, I want to override the default 30-second chunk cap per model in the manifest, so that models with strong long-form ability can use longer chunks when desired.
59. As a model owner, I want GPU memory reservations enforced by runtime settings (vLLM memory utilization for vLLM workers and PyTorch process memory fraction for Transformers workers), so that declared reservations have real effect.
60. As an engineer, I want deterministic unit and contract tests that use fake workers and adapters without GPU or model weights, so that the core behavior is testable anywhere.
61. As an engineer, I want GPU smoke and load scripts to run on the target host with real weights, so that each enabled model is verified end to end before external apps depend on it.
62. As an engineer, I want the internal worker contract to be small and uniform (health, capabilities, transcribe chunk list), so that adding a new runtime image is a contained change.
63. As an engineer, I want queued and in-flight jobs to survive a gateway restart by resuming from persisted chunk progress, so that a deploy or crash does not lose long transcriptions.
64. As an engineer, I want all temporary audio and failures cleaned up on startup and terminal transitions, so that disk usage stays bounded even after crashes.
65. As an engineer, I want this solution documented with a spec, architecture decision records, a glossary, and implementation tickets, so that implementation can proceed without re-litigating settled decisions.

## Implementation Decisions

### 1. Deployment topology and responsibilities

- Single-host Ubuntu deployment with Docker Compose. Kubernetes, Swarm, and multi-host deployment are out of scope.
- Two long-running Compose services: **gateway** and **supervisor**. Workers are created dynamically by the supervisor from pre-loaded images using Docker labels for ownership (`managed`, stack, model ID), and are attached to a private internal network.
- Only the gateway publishes a public API port (default 8080). The gateway exposes a separate ops port (default 9090) for health and metrics, bound to localhost by default. Workers and supervisor are not published on host ports.
- The supervisor is the only component with the Docker socket mounted. The gateway talks to the supervisor over an internal HTTP API authenticated with an internal token stored in a secret file. Workers also require the internal token on their internal endpoints.
- The supervisor enforces an allowlist of worker runtime images and labels/names containers so it can reconcile or remove only managed containers.
- Shared state lives in a single host directory bind-mounted into gateway and workers (gateway read-write, workers read-only for audio/model access). Docker named volumes are not used for state so operators can inspect and back it up directly.

### 2. Runtime images and pinned dependency stacks

Four images are built and bundled:

1. **gateway** — Python 3.12, FastAPI, ffmpeg, `onnxruntime` (CPU), bundled Silero VAD ONNX model (MIT), no CUDA. SQLite and audio staging live on the state directory. Does not include model libraries.
2. **worker-qwen-hf** — Python 3.12, `qwen-asr==0.0.6`, `transformers==4.57.6`, CUDA 13.x PyTorch; serves fihrIA-ASR 0.6B/1.7B and MoulSot v0.3 through qwen-asr's Transformers backend. No vLLM in this image (qwen-asr's vLLM extra pins vLLM 0.14.0 in a separate environment and is not bundled in v1).
3. **worker-vllm** — pinned `vllm/vllm-openai` release v0.35.0 (CUDA 13.2, Python 3.14 base) plus `mistral-common[audio]` and the worker adapter layer. Serves Voxtral Mini 3B and Small 24B via an internal vLLM OpenAI server on a loopback-only port inside the worker container, using the Mistral tokenizer/config/load flags. Reserved for streaming Voxtral Realtime in phase 2.
4. **worker-transformers5** — Python 3.12, `transformers>=5.2` (exact patch pinned at build time), `mistral-common[audio]`, CUDA 13.x PyTorch. Serves Voxtral Realtime 4B and Voxtral Realtime 4B Arabic in offline batch mode and provides the generic Hugging Face Transformers adapter.

All workers set `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, disable telemetry, and receive local snapshot directories as read-only mounts. No runtime downloads or license network checks are permitted.

### 3. Model manifest and configuration

- A single model manifest is validated at startup by gateway and supervisor (and by preflight). Fields per entry: `id`, `enabled`, `aliases`, `adapter`, `path` (host absolute directory), `gpu_ids`, `gpu_memory_utilization`, `tensor_parallel_size`, `preload`, `idle_ttl_seconds`, `chunk_max_seconds`, `languages`, `capabilities`, `adapter_options`, and worker concurrency.
- Enabled entries require an existing readable directory containing the expected files for that model family; disabled entries are templates and ignore path requirements. The manifest includes disabled templates for `fihria-asr-0.6b`, `fihria-asr-1.7b`, `moulsot-0.3`, `voxtral-mini-3b`, `voxtral-small-24b`, `voxtral-realtime-4b`, and `voxtral-realtime-4b-arabic`.
- Public model IDs are the manifest `id`; optional aliases resolve to the same model. Every transcription request must specify `model`; there is no implicit default model. Unknown or disabled models return an OpenAI-style model-not-found error.
- Model paths are arbitrary host absolute directories; workers mount them read-only. Only complete Hugging Face snapshot directories (BF16 safetensors) are supported in v1. GGUF and llama.cpp are out of scope.
- GPU validation: for every enabled model, the declared `gpu_memory_utilization` is added to each GPU in `gpu_ids`; if any GPU total exceeds 1.0, startup fails. `tensor_parallel_size` must equal the number of listed GPUs. An explicit global override allows oversubscription as a warning.
- Config changes require a restart. No manifest hot reload or runtime registration.
- Global settings include API/ops ports, sync max duration (default 120 s), max upload size (default 200 MB) and duration (default 2 h), base64 max size (default 10 MB), sync max wait (default 300 s), worker startup timeout (default 300 s), retention (default 7 days), rate limit default (60 requests/minute per key), chunk max seconds default (30), and URL allowlist (empty = URL fetch disabled).

### 4. Public API contract

- Authentication: bearer API keys loaded from a secret configuration file; each key has a label, optional allowed-model list, and optional rate limit. Admin key is separate; admin endpoints are disabled if no admin key is configured. Health and readiness on the ops port are unauthenticated within the internal/ops listener; metrics are on the ops port.
- `POST /v1/audio/transcriptions` — OpenAI-compatible multipart request fields: required `model` and `file`; optional `language`, `response_format` (`json` default, `text`, `verbose_json`, `srt`, `vtt`), and `timestamp_granularities[]` (only segment-level accepted; word-level rejected as unsupported). Synchronous only when duration and upload limits permit and duration is at most `sync_max_duration`; larger audio returns 422 with guidance to use the jobs endpoint. `verbose_json` includes task, language, duration, and segments with start/end/text. `srt`/`vtt` are generated from segments. If an adapter returns no usable chunks, formats requiring segments are rejected rather than fabricated.
- `POST /v1/jobs` — native async job submission via multipart upload or JSON body with model, optional language, and audio supplied as base64 or allowlisted URL. Accepts up to max upload/duration limits. Returns 202 with a job object.
- `GET /v1/jobs`, `GET /v1/jobs/{id}` — list and inspect the caller's jobs (newest first); a succeeded job includes the normalized result: `text`, `language`, `duration_seconds`, `segments` (start, end, text), `model`, and `chunk_count`.
- `POST /v1/jobs/{id}/cancel` — cancels a queued job immediately; for a running job, sets cancellation so it stops after the current chunk completes.
- `DELETE /v1/jobs/{id}` — deletes the job record and result owned by the caller.
- `GET /v1/models` — OpenAI-style list of enabled models with capabilities, languages, aliases, and availability derived from worker state; no admin-only fields.
- Admin endpoints (admin key only): worker/model state and queue depth; preload/unload model; list all jobs across keys; recent error summaries. Endpoint details are identical to regular API style under the admin namespace.
- Error envelope follows the OpenAI error shape with `message`, `type`, `code`, and `param`. Specific mappings: 401 invalid/missing key, 403 key not allowed to use model or admin action, 404 unknown/disabled model or job, 413 upload too large, 415 unsupported audio type, 422 validation/duration/unsupported capability, 429 rate limited, 503 sync wait timeout or worker unavailable (with `Retry-After`).
- Language hints are normalized to ISO 639-1/BCP-47; if a model declares a language list, unsupported hints are rejected with 422 before any worker starts. Adapters normalize detected language where possible; fihrIA language prefixes such as `Darija` map to a canonical code and raw-safe parsing handles outputs without the `<asr_text>` marker.
- `adapter_options` is a namespaced free-form JSON object passed to the adapter and validated there; it does not relax generic schema validation.

### 5. Audio ingestion and segment generation

- Inputs accepted: multipart file upload, JSON base64 for small clips, and internal HTTP(S) URL fetch only when an allowlist is configured (disabled by default). URL fetching enforces allowlist, timeout, redirect policy, and size/duration limits.
- All accepted audio is converted with ffmpeg to 16 kHz mono WAV in the state directory; normalization failures map to 415/422. Original uploads are removed as soon as normalization succeeds or fails.
- Silero VAD ONNX (MIT, pinned version, ~2.3 MB) runs on CPU in the gateway via onnxruntime. Speech regions are grouped at silence boundaries into chunks up to the model's `chunk_max_seconds` (default 30 s); mid-speech splitting occurs only when one speech region exceeds the cap, at the least-bad median split. Models may declare a larger cap for longer context.
- The worker transcribe contract receives the normalized audio path and an ordered list of chunks with paths, start/end offsets, and per-request options, and returns per-chunk text and language. The gateway constructs final segments from chunk offsets and returned texts. Synchronous requests send their full chunk list in one worker call (the worker may batch internally). Asynchronous jobs are scheduled in chunk-sized units: each worker call carries one chunk or a small configured batch, and the gateway persists chunk progress after each call, so priority scheduling, cancellation, and restart resume take effect between chunks. Text-only models are handled uniformly; no forced aligner model is bundled in v1.
- Job audio path and chunk files persist until the job reaches a terminal state, while the gateway persists per-chunk completion so a restarted gateway can resume a running job.
- Word timestamps, diarization, speaker labels, and translation are capability-flagged as unsupported in v1 and rejected when requested.

### 6. Jobs, queues, and worker lifecycle

- Async jobs are persisted in SQLite in the state directory owned by the gateway. States: `queued`, `running`, `succeeded`, `failed`, `cancelled`. Cancellation of a running job takes effect after the current chunk completes. On gateway startup, queued jobs remain queued and interrupted running jobs return to queued and resume from persisted chunk progress. Orphaned audio for jobs that no longer exist is cleaned up periodically and at startup.
- Infrastructure/cold-start failures are retried once; deterministic model and validation errors are not retried. Jobs store an error summary with code and message.
- Ownership is by API key identity (key label/id); regular keys can only see, cancel, and delete their own jobs. Admin can list all jobs.
- Per-model scheduler with two priority classes: synchronous interactive requests are scheduled ahead of queued async chunks; FIFO within each class. A running chunk is never preempted. Worker concurrency defaults to 1 and is configurable per model; up to that many worker calls may be in flight, and a single job's chunks execute in order. Sync requests wait at most `sync_max_wait_seconds` (default 300 s), including cold-start and queue wait, then fail with 503 and `Retry-After`. Async queues have configurable depth limits.
- Worker lifecycle: supervisor starts `preload` workers at boot and keeps them warm until manual unload or restart; lazy workers start on first required job and unload after `idle_ttl_seconds` (default 900 s) of no requests. Startup readiness polls the worker health endpoint with `worker_startup_timeout_seconds` (default 300 s). Crashed/unhealthy workers are detected, failed work is retried once where appropriate, and worker containers are torn down/recreated.
- Workers receive GPU access via Docker device requests for only their `gpu_ids`; vLLM workers get `--gpu-memory-utilization` and `--tensor-parallel-size`; Transformers workers apply `torch.cuda.set_per_process_memory_fraction` based on the declared reservation. `preload` workers are not stopped by idle TTL.

### 7. Worker adapter contract and model runtimes

- Internal worker HTTP contract: `GET /health`, `GET /capabilities`, `POST /transcribe`. `/transcribe` takes model path reference already mounted, a chunk list (file paths + start/end offsets), optional language hint, and adapter options; returns chunks with text/language. All responses are normalized JSON. Workers require internal token.
- Each adapter declares capabilities for `/v1/models` and validation: languages, `segments`, `native_long_form`/chunk behavior, max chunk seconds override, and supported adapter options.
- **worker-qwen-hf adapters**: fihrIA-ASR 0.6B/1.7B and MoulSot v0.3 load from local snapshot directories using qwen-asr 0.0.6 / Transformers 4.57.6. fihrIA needs the 89k Darija tokenizer and manual-safe decoding/EOS handling (tokenizer `<|im_end|>` id rather than hardcoded Qwen2 EOS ids) and output parsing for `language <Name>` with or without `<asr_text>`. Chunks are processed with configurable batch size and `max_new_tokens` derived from chunk duration. No network calls.
- **worker-vllm adapters**: Voxtral Mini 3B 2507 and Small 24B 2507 served by pinned vLLM v0.35.0. Worker starts an internal loopback vLLM OpenAI server with `--tokenizer-mode mistral --config_format mistral --load_format mistral`, served model name, GPU memory utilization, tensor parallel size, and max model length from manifest; audio file size and decode duration environment limits are raised appropriately for chunk sizes. Adapter calls `/v1/audio/transcriptions` per chunk (concurrently up to configured batch concurrency) and normalizes text. Voxtral Realtime streaming over `/v1/realtime` is phase 2.
- **worker-transformers5 adapters**: Voxtral Realtime 4B (`mistralai/Voxtral-Mini-4B-Realtime-2602`) and Voxtral Realtime 4B Arabic (`Voxtral-Mini-4B-Realtime-Arabic`) in offline batch mode via Transformers ≥5.2 `AutoProcessor` + `VoxtralRealtimeForConditionalGeneration` with mistral-common audio preprocessing; plus a generic Hugging Face adapter for compatible local snapshot models.
- Model template entries ship disabled. `languages` in manifest must reflect model capabilities (for example Voxtral Mini/Small: en, es, fr, pt, hi, de, nl, it; Voxtral Realtime: en, fr, es, de, ru, zh, ja, it, pt, nl, ar, hi, ko; fihrIA/MoulSot primarily Darija/Arabic with code-switching).
- New runtime families require a new worker image and adapter implementation; new models in an existing runtime family require only a manifest entry.

### 8. Observability and admin

- Gateway emits structured JSON logs to stdout with request ID, API key label (never the key), model ID, job ID, duration, and status; workers and supervisor emit JSON logs with worker/model IDs.
- Prometheus metrics on ops port include request counts/latencies by endpoint/model/status, queue depth, job states, worker states, cold-start counts/durations, chunk counts, and errors.
- Admin API gated by admin key: list worker/model state and queue depth; load/unload model; list all jobs; recent error summaries (bounded in memory). No manifest reload.
- Health endpoints: liveness for process health, readiness for gateway+DB+supervisor connectivity; Docker Compose uses appropriate health checks.

### 9. Offline packaging and target host

- Host baseline: Ubuntu with Docker Engine, Compose plugin, NVIDIA driver R580 or newer, NVIDIA Container Toolkit, and two visible H200 GPUs. Worker stacks target CUDA 13.x (vLLM v0.35.0 image is CUDA 13.2; Python 3.12 worker images use CUDA 13.x PyTorch).
- Build scripts run on a connected machine: build the four pinned images, then produce an offline bundle containing compressed `docker save` image tarballs, Compose configuration, example configs, operational scripts, and deployment docs. Model weights are never in the repo or bundle.
- Target scripts: preflight (checks OS/driver/Docker/Compose/NVIDIA runtime/GPU visibility/disk/ports/manifest model paths/reservations), load images, start stack, stop, smoke GPU (short bundled WAV per enabled model through the public API, verifying segments/format/timing), and optional load script.
- Repository contains no application code in this spec-only deliverable; implementation follows the tickets in `.scratch/stt-server/issues/`.

### 10. Defaults summary

| Setting | Default |
| --- | --- |
| API port / ops port | 8080 / 9090 (ops bound localhost) |
| Sync max duration | 120 s |
| Max upload / duration | 200 MB / 2 h |
| Base64 max | 10 MB |
| Chunk cap | 30 s (per-model override allowed) |
| Sync priority | sync before queued async chunks |
| Sync max wait | 300 s then 503 + Retry-After |
| Worker concurrency | 1 per model (configurable) |
| Worker startup timeout | 300 s |
| Lazy idle TTL | 900 s (preload models stay warm) |
| Job retention | 7 days (audio deleted at terminal state) |
| Rate limit | 60 requests/min per API key (configurable) |
| URL fetch | disabled unless allowlist configured |
| Logs / metrics | JSON stdout / Prometheus on ops port |

## Testing Decisions

- Test external behavior through the highest seam: the public HTTP API with a deterministic fake worker/adapter and an in-process fake supervisor boundary. Do not test implementation internals or mock library calls when a contract fake can exercise the real pipeline.
- Gateway unit/contract tests cover: manifest validation (including reservations/oversubscription override/aliases/templates), API key auth and model allowlists, admin gating, OpenAI-compatible request parsing and response formats (`json`, `text`, `verbose_json`, `srt`, `vtt`), error mappings, capability validation, audio ingestion limits/base64/allowlisted URL, ffmpeg normalization command behavior, VAD chunking/offset stitching on fixture audio, job state machine and persistence across restart, key-scoped ownership, cancellation timing, retention cleanup, rate limits, two-class priority queue ordering, sync timeout, and worker cold-start/lazy idle behavior.
- Worker adapter contract tests use a shared contract suite against each fake adapter/response fixture: chunk list input, normalized chunk output, capabilities, health, error responses, offline env. Real model runtime tests are not part of default unit tests because CI has no GPU or weights. Adapter-specific parsing tests cover fihrIA language-prefix parsing with/without `<asr_text>`, EOS-safe decoding configuration, optional language handling, and generic fallback adapter config validation using fixtures, not real weights.
- Testing approach for runtime images: pure Python adapter logic is unit-testable without importing heavy runtimes when possible (dependency seams); mockable HTTP boundaries are used for vLLM internal server interaction; worker `/transcribe` and `/capabilities` behavior is verified through fake runtime modes where feasible. Docker image smoke tests and real-model GPU smoke tests are scripts run manually on the target host, not required in default unit test runs.
- Script and config tests: shell/Python-level syntax checks and dry-run validation for offline bundle creation and preflight checks where feasible without Docker/GPU. Smoke/load scripts are exercised on the target host with real weights.
- Test fixtures include small generated WAV/MP3/FLAC clips, a fake adapter that echoes deterministic segments and configurable delays/errors, and synthetic manifests. Tests never download models or require network access.

## Out of Scope

- Live WebSocket/streaming transcription (Voxtral Realtime `/v1/realtime`) — phase 2; the adapter contract leaves room for a streaming capability.
- Word-level timestamps, diarization/speaker labels, translation endpoints, and custom vocabulary/context prompting beyond namespaced adapter options.
- Webhooks/callbacks for async job completion.
- GGUF/llama.cpp runtime, CPU inference workers, and quantized model support.
- Kubernetes, Swarm, multi-host/multi-instance gateways, and distributed queues/databases.
- Manifest hot reload, runtime model registration, and admin UI.
- Built-in TLS termination, mTLS, JWT/OIDC, and user management; only static bearer API keys + optional admin key.
- Bundling model weights in the repository or in the image/offline bundle.
- qwen-asr vLLM backend worker image (vLLM 0.14.0) — benchmark on target later and add separately if Transformers backend throughput is insufficient.
- Model training/fine-tuning, audio enhancement/denoising beyond normalization, and storage of original audio beyond temporary processing.
- Any cloud/online service integration or runtime model downloads.

## Further Notes

- Verified runtime facts (December 2026): qwen-asr 0.0.6 (PyPI) and fihrIA model card specify Python 3.10–3.12, `transformers==4.57.6`, and a vLLM extra pinning `vllm==0.14.0` in its own environment; fihrIA requires special output/EOS handling and is Apache-2.0; MoulSot v0.3 is Qwen3-ASR-1.7B based, Apache-2.0; Voxtral Mini 3B/Small 24B and Realtime 4B/Arabic are Apache-2.0; Voxtral Mini/Small served via vLLM with Mistral format flags; Voxtral Realtime requires vLLM ≥0.20 for streaming and Transformers ≥5.2 for offline batch; vLLM v0.35.0 release images are CUDA 13.2 (driver R580+; compatibility mode available for older datacenter drivers); vLLM OpenAI transcription endpoints default to 25 MB / 600 s limits; Silero VAD ONNX v6.x is MIT-licensed and runnable CPU-only with onnxruntime.
- Implementation-time verifications: pin exact Transformers 5.x patch for worker-transformers5, verify fihrIA sample clip parsing/EOS against `qwen-asr==0.0.6`, verify vLLM v0.35.0 serve flags for Voxtral Mini/Small with local paths, and verify Silero VAD threshold/split behavior on real recordings. These do not change the design; they are acceptance checks in the corresponding tickets.
- Host driver assumption is R580+ (CUDA 13.x). If the target host differs, adjust worker PyTorch/vLLM image pins on the connected build host before bundling; preflight must fail clearly with the required baseline.
- Model weight directories must be complete Hugging Face snapshots including tokenizer/config files and Voxtral `params.json`/`tekken.json` as applicable; only BF16 safetensors are supported in v1.
- Compiled decisions are recorded in `docs/adr/`; vocabulary is defined in `GLOSSARY.md`.
