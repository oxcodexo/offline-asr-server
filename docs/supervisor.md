# Supervisor, Compose stack, and worker lifecycle

The deployment has two long-running Compose services and dynamically managed
per-model worker containers:

- **gateway** — public OpenAI-compatible API on `:8080` (including the
  `/v1/admin` API when an admin key is configured), plus an ops listener on
  host `127.0.0.1:9090` (`/healthz`, `/readyz`, `/metrics`). It never has
  Docker access.
- **supervisor** — private control plane on the internal network (`:9100`).
  It is the only service with `/var/run/docker.sock` and creates/starts/stops
  one worker container per enabled model.
- **workers** — created by the supervisor from the manifest, attached only to
  the private `asr_internal` network, with no published host ports. They
  require the internal bearer token and read model snapshots and shared state
  read-only.

## Compose deployment

Files:

- `compose.yaml` — gateway + supervisor only, restart policies, healthchecks,
  public API and localhost ops ports, read-only config/secret/model mounts.
- `compose.prod.yaml` — production image-only Compose definition (`pull_policy:
  never`, no build directives) copied into the offline bundle as `compose.yaml`;
  see `docs/deployment.md` for bundle build, target preflight, image loading,
  and start/stop/status/logs scripts (and direct Compose equivalents).
- `docker/gateway.Dockerfile` — Python 3.12, FastAPI/Uvicorn/ONNX Runtime,
  ffmpeg, bundled Silero VAD, no Docker socket, non-root `gateway` user.
- `docker/supervisor.Dockerfile` — Python 3.12 control plane, no model
  runtimes or secrets copied into the image. This is the additional supervisor
  image alongside the gateway and three worker runtime images; only images for
  adapters of enabled models need to be built for a given deployment.
- `config/gateway.example.toml` — includes `[ops]` and `[supervisor]`.
- `config/supervisor.example.toml` — lifecycle settings and pinned image
  allowlist.
- `config/models.example.toml` — model manifest (all templates disabled).
- `config/secrets.example.toml` — API keys, optional `[admin]` key, and shared
  internal token.

Host paths are intentionally identical inside and outside containers because
the supervisor asks the host Docker daemon to bind-mount model snapshots and
the state directory into workers using the manifest/config absolute paths:

- `/var/lib/asr` — shared state; read-write in the gateway, read-only in the
  supervisor and workers. Owned by gateway UID `10001` when using the example
  image.
- `/models` — read-only model snapshot root (paths such as
  `/models/fihria-asr-0.6b` in the manifest).
- If model snapshots live outside `/models`, add the same absolute path as a
  read-only bind mount to both `gateway` and `supervisor` (for example in a
  Compose override file). Both validate manifest snapshot files inside their
  containers, and the supervisor passes that same host path to worker
  bind mounts through the host Docker daemon.
- Secrets are bind-mounted read-only into gateway and supervisor at
  `/run/secrets/asr-secrets.toml`; they are never copied into images.

Prepare configuration and directories on the Docker host:

```sh
sudo install -d -o 10001 -g 10001 -m 0750 /var/lib/asr
sudo install -d -m 0755 /models
cp config/gateway.example.toml config/gateway.toml
cp config/supervisor.example.toml config/supervisor.toml
cp config/models.example.toml config/models.toml
cp config/secrets.example.toml config/secrets.toml
# Edit paths, enabled models, API keys, and internal tokens.

# Build the worker runtime image(s) with tags matching [docker.images] in
# supervisor.toml, for example:
docker build -f docker/worker-qwen-hf.Dockerfile -t asr/worker-qwen-hf:0.1.0 .
docker build -f docker/worker-vllm.Dockerfile -t asr/worker-vllm:0.35.0 .

docker compose up -d --build
docker compose ps
```

The gateway example config already points at `http://supervisor:9100`, and
`config/models.toml` paths should be under `/models`. The supervisor settings
default to network `asr_internal`, stack ID `stt-server`, worker port `9002`,
startup timeout `300` seconds, and idle check interval `5` seconds. Only the
gateway publishes ports (`8080` public and `127.0.0.1:9090` ops); the
supervisor publishes none.

## Supervisor configuration and ownership

`config/supervisor.example.toml` documents all settings. Important parts:

- `[docker.images]` is the adapter → pinned image allowlist. Unknown adapter
  keys, empty values, `:latest`, and unpinned tags are rejected at startup. An
  enabled model whose adapter has no allowlisted image fails startup.
- `[docker] network` is the private network workers join; `stack_id` scopes
  ownership labels.
- `[docker] startup_timeout_seconds` (alias `worker_startup_timeout_seconds`)
  defaults to `300`; `request_timeout_seconds` bounds health probes.
- `lease_ttl_seconds` (default `900`) expires abandoned request leases; keep it
  above the gateway worker request timeout so in-flight work keeps its lease.
- `[manifest]` and `[state]` paths are resolved relative to the supervisor
  config directory if not absolute.

Managed worker containers carry labels:

- `asr.managed=true`
- `asr.stack=<stack_id>`
- `asr.model-id=<manifest model id>`
- `asr.worker-id=<container/worker id>`
- `asr.adapter=<adapter>`
- `asr.runtime=<fake|worker-qwen-hf|worker-vllm|worker-transformers5>`

Container names/worker IDs are `asr-<stack>-<model>` sanitized to Docker-safe
characters. Workers are created only from the allowlisted image, with the model
snapshot directory and shared state directory mounted read-only at identical
absolute paths, offline environment variables (`HF_HUB_OFFLINE=1`,
`TRANSFORMERS_OFFLINE=1`, telemetry disabled, etc.), the internal token, model
path/ID, GPU IDs, GPU memory utilization, tensor-parallel size, adapter
options JSON, host/port, `NVIDIA_DRIVER_CAPABILITIES=compute,utility`, and
`NVIDIA_VISIBLE_DEVICES` restricted to the declared GPU IDs. Docker
`DeviceRequests` also request only the model's declared `gpu_ids`.

Cleanup and orphan reconciliation only touch containers matching both
`asr.managed=true` and this supervisor's `asr.stack` (and model ID when
cleaning up one model); unlabeled or other-stack containers are never modified
or removed.

## Lifecycle behavior

- **Preload:** models with `preload = true` are started when the supervisor
  starts and are never removed by idle TTL. Operators can also preload a
  stopped model or unload a running one through the admin API; both actions are
  idempotent and go through the supervisor.
- **Busy unload:** unloading a worker with active leases transitions it to
  `stopping`, waits for in-flight work to drain, then removes the container so
  active requests are not lost.
- **Lazy start:** models with `preload = false` start on the first ensure
  request. Concurrent requests for the same stopped model coalesce onto one
  container startup.
- **Idle unload:** every `idle_check_interval_seconds`, lazy workers with no
  active leases and no in-flight work are stopped and their containers removed
  after `idle_ttl_seconds` (manifest default `900` seconds). Preload models stay
  warm.
- **Startup timeout:** after creating/starting a worker, the supervisor polls
  container state and `GET /health` (with the internal token) until
  `startup_timeout_seconds`. An exited container fails immediately; timeout or
  early exit removes the failed container, marks the model `unhealthy`, logs a
  clear error, and degrades supervisor readiness.
- **Crash/unhealthy recovery:** the maintenance loop inspects each running
  worker container and probes its health. Crashed containers or repeated health
  failures remove and recreate the worker, and unhealthy models are retried on
  subsequent health ticks (including failed preloads). Leases held by requests
  remain attached to the model while recreation happens.
- **Orphan cleanup:** at startup the supervisor lists managed containers for
  its stack and removes leftovers from a previous run before starting preloads.

The supervisor private API (reachable only on `asr_internal`, no host port):

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/healthz` | Liveness (unauthenticated) |
| `GET` | `/readyz` | Readiness; `503` with unhealthy model IDs when degraded |
| `GET` | `/v1/workers` | List model worker statuses |
| `GET` | `/v1/workers/{model_id}` | Report one worker status (disabled/unknown → 404) |
| `POST` | `/v1/workers/{model_id}/ensure` | Ensure running, return internal address + lease |
| `POST` | `/v1/workers/{model_id}/release` | Release a request lease |
| `POST` | `/v1/workers/{model_id}/stop` | Stop and remove a worker |
| `POST` | `/v1/workers/{model_id}/preload` | Idempotently start a worker without a lease |
| `POST` | `/v1/workers/{model_id}/unload` | Drain leases then stop and remove a worker |

All `/v1/workers...` endpoints require `Authorization: Bearer <internal token>`
from the shared secrets file. Unknown or disabled model IDs return 404; invalid
or missing tokens return 401. `/healthz` and `/readyz` are unauthenticated
probes on the private network (no host ports) used by Compose health checks
and gateway readiness; the supervisor health check targets `/readyz` so a
degraded control plane is visible in `docker compose ps`.

## Gateway routing and readiness

When `[supervisor] base_url` is configured, the gateway acquires a worker route
from the supervisor before transcribing and calls the returned internal worker
address with the same internal token and request ID. While a model is
cold-starting or being recreated, requests wait on the supervisor ensure call;
the gateway's supervisor client timeout (`310` seconds default) is longer than
the worker startup timeout. If startup fails or the supervisor is unreachable,
the gateway returns `503` with `Retry-After` and a clear error code/message.

The gateway ops listener exposes:

- `GET /healthz` — `200 {"status":"ok"}` while the process is alive.
- `GET /readyz` — checks the writable state directory, SQLite job database,
  enabled model manifest, and supervisor control-plane readiness; returns `503`
  with `status: degraded` and per-check details when any check fails.
- `GET /metrics` — unauthenticated Prometheus text format metrics: HTTP request
  counts and latency by endpoint/model/status, queue depth and in-flight calls
  per model and class, async job counts by state, worker states, cold-start
  counts/durations (including admin-triggered preloads), processed chunks,
  retries, and failure counters. Labels are bounded to model IDs, states,
  classes, endpoints, and status codes — never API keys, job IDs, or request
  IDs. Each response carries `X-Request-ID`, and ops requests are logged as
  structured JSON without being counted in public HTTP metrics.

Ops routes are served only by the separate `[ops]` listener, never on the
public API listener. Compose healthchecks target the supervisor `/readyz` and
gateway ops `/readyz` endpoints; the ops port is published only on
`127.0.0.1`.

Without `[supervisor]`, the gateway retains legacy static `model.worker_url`
routing for local development.

## Admin API

Admin routes live under `/v1/admin` on the public gateway listener and require
the separate `[admin]` key from the secrets file via
`Authorization: Bearer <admin-key>`. If no admin key is configured, admin
routes return `404`. Regular API keys receive `403`, and missing or invalid
admin credentials receive `401`. Admin keys are never logged.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/admin/models` (alias `/v1/admin/workers`, `/v1/admin/state`) | Per-model worker state, queue depth by class, and in-flight counts |
| `GET` | `/v1/admin/models/{model_id}` (alias `/v1/admin/workers/{model_id}`) | Single model state |
| `POST` | `/v1/admin/models/{model_id}/preload` | Idempotent worker preload (worker alias supported) |
| `POST` | `/v1/admin/models/{model_id}/unload` | Idempotent drain-and-unload |
| `GET` | `/v1/admin/jobs` | Paginated all-keys job listing with owner, status, and model filters and result/error summaries (no raw transcripts) |
| `GET` | `/v1/admin/errors` | Bounded in-memory recent errors with code, message, model, job ID, request ID, and timestamp |

Preload/unload return `503` with `Retry-After` when the supervisor is
unavailable or startup fails.

## Structured logs

Gateway, supervisor, and worker logs are JSON lines on stdout with `timestamp`,
`level`, `component`, `message`/`event`, `request_id`, relevant `model_id`,
`job_id`, and `worker_id` fields, `status_code`, duration fields, and
`error_code` where applicable. The gateway generates a request ID when a client
does not supply `X-Request-ID` and propagates it to supervisor and worker
calls; every response includes `X-Request-ID`. API key labels (not values),
internal tokens, audio bytes, and transcript text are redacted or omitted by
default.

## Docker-host verification

`scripts/verify_docker_stack.py` demonstrates request-triggered worker creation,
health, transcription, and idle removal against a running stack. Configure a
lazy model (`preload = false`), for example with a short `idle_ttl_seconds = 30`
for a quick check, enable it in `config/models.toml`, and start the stack.

```sh
# Use any short real speech clip accepted by the configured model.
python3 scripts/verify_docker_stack.py \
  --gateway-url http://127.0.0.1:8080 \
  --ops-url http://127.0.0.1:9090 \
  --api-key "$ASR_API_KEY" \
  --model fihria-asr-0.6b \
  --audio /path/to/sample.wav \
  --stack-id stt-server \
  --idle-timeout 30
```

The script fails if a worker for the model already exists, verifies `/readyz`,
sends a transcription request through the public API, confirms one managed
worker container is running with expected labels and no published host ports,
runs the worker `/health` endpoint inside the container with the internal token,
and polls Docker until the supervisor removes the container after the idle TTL.
It prints a JSON summary and never prints API keys or the internal token.
