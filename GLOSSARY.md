# Glossary

Terms used across the ASR server spec, ADRs, and tickets.

## Gateway

The public-facing HTTP service. It owns authentication, request validation, audio normalization, VAD chunking, queues, job persistence, response formatting, retention, metrics, and the admin API. It never talks to the Docker daemon.

## Supervisor

The private internal service that owns Docker access and manages model worker containers. It validates GPU reservations, preloads or lazily starts workers, health-checks them, unloads idle lazy workers, and reaps orphaned managed containers.

## Worker

A short-lived or preloaded container serving one configured model. Workers expose the internal worker contract on the private network and are created from a runtime image according to the model manifest.

## Managed worker container

A worker container created by the supervisor with ownership labels: `asr.managed=true`, `asr.stack` (the supervisor's stack ID), `asr.model-id`, `asr.worker-id`, `asr.adapter`, and `asr.runtime`. Stopping, removal, and orphan reaping only touch containers carrying the managed label and matching stack ID (plus model ID for per-model cleanup); unlabeled and other-stack containers are never modified.

## Stack ID

The supervisor's ownership scope for managed worker containers (default `stt-server`), stored in the `asr.stack` label. It is distinct from a worker's runtime stack (qwen-asr/Transformers 4, vLLM, or Transformers 5).

## Worker runtime image

One of the three pinned images that contain a model runtime and adapters: `worker-qwen-hf` (qwen-asr/Transformers 4 stack), `worker-vllm` (vLLM stack), or `worker-transformers5` (Transformers 5 stack).

## Adapter

The model-family-specific code inside a worker that implements the internal worker contract, capabilities, and model-specific loading, inference, and output normalization for one runtime family.

## Model manifest

The single configuration document declaring enabled and disabled model entries: model ID, aliases, adapter, local weight path, GPU placement, memory reservation, tensor-parallel size, lifecycle settings, chunk cap, languages, capabilities, worker concurrency, and adapter-specific options.

## Model ID

The public identifier for a configured model in the manifest. Requests select models by ID or alias; there is no implicit default model.

## Alias

An optional alternative public name in a model manifest entry that resolves to the same model ID.

## Model template

A disabled manifest entry pre-populated for a known model family (for example fihrIA-ASR, MoulSot, Voxtral variants) so an operator only needs to set a path and enable it.

## Adapter options

A namespaced, free-form option object in a request that is passed through to the adapter and validated there, separate from the shared request schema.

## Capability

A model feature declared by the manifest or adapter and advertised on model discovery, such as supported languages, segment output, or chunk cap override. Unsupported requested capabilities are rejected before a worker starts.

## Reservation

The declared fraction of GPU memory (`gpu_memory_utilization`) assigned to an enabled model on each GPU it uses. Per-GPU reservation totals must be at most 1.0 unless an explicit oversubscription override is set.

## Preload

A model lifecycle setting. Preloaded models start when the stack starts and stay warm until manual unload or restart; they are not stopped by idle TTL.

## Lazy model / idle TTL

A model that starts on first request and is unloaded by the supervisor after a period with no work (default 900 seconds).

## Sync request

A request to the OpenAI-compatible transcription endpoint that is processed synchronously within the sync duration cap (default 120 seconds). Sync requests are scheduled ahead of queued async chunks for the same model.

## Async job

A durable request submitted to the native jobs API that is processed in chunks, persisted in SQLite, owned by its creating API key, and polled or cancelled through the jobs endpoints.

## Chunk

A VAD-aligned piece of normalized audio sent to a worker for transcription. Chunks are grouped at silence boundaries up to the model's `chunk_max_seconds` cap (default 30 seconds), splitting mid-speech only when a single speech region exceeds the cap.

## Segment

A timestamped transcript span (`start`, `end`, `text`) produced by stitching a chunk's worker result with its VAD offset. Segments power `verbose_json`, SRT, and VTT output.

## VAD

Voice activity detection. The gateway runs a pinned Silero VAD ONNX model on CPU to find speech regions used to build chunks.

## State volume

The shared host directory mounted read-write into the gateway and read-only into workers. It holds the SQLite job database and temporary normalized/chunk audio.

## Job store

The gateway-owned SQLite database on the state volume holding job state, ownership, chunk progress, results, and expiry metadata.

## API key

A static bearer key from the secret configuration file used by external applications to authenticate public API requests. Keys have a label, optional allowed-model list, and optional rate limit; keys can only see their own jobs.

## Admin key

A separate secret key that gates admin-only endpoints (worker/model state, preload/unload, all jobs, recent errors). Admin endpoints are disabled when no admin key is configured.

## Internal token

A shared secret used on the private network between gateway and supervisor, and between gateway and workers. It is never exposed to API clients.

## Ops port

The gateway's separate localhost-bound listener for liveness, readiness, and Prometheus metrics.

## Offline bundle

The generated deployment package built on a connected machine containing compressed Docker image tarballs, Compose configuration, example configs, scripts, and docs. It never contains model weights.

## Preflight

A target-host validation script that checks Ubuntu, NVIDIA driver R580+, Docker, Compose, NVIDIA runtime, GPU visibility/count, disk, ports, manifest validity, and model paths before startup.

## Smoke test

A target-host script that exercises each enabled model through the public API with short audio to verify transcription, segments, formats, and timing using real weights.

## Load test

A target-host script that drives concurrent synchronous transcriptions and asynchronous jobs through the public API, optionally cancels a deterministic subset, and reports failure counts, latency percentiles, queue/processing times, and throughput against configured thresholds using bundled speech fixtures.

## Voxtral Realtime batch

Offline transcription of Voxtral Realtime 4B or its Arabic fine-tune through the Transformers 5 worker image. Streaming over `/v1/realtime` is a separate phase-2 capability.

## Capability validation

Gateway-side check that a request's model, language, response format, and options are allowed by the declared model capabilities, returning a deterministic 4xx error before any cold worker is started.
