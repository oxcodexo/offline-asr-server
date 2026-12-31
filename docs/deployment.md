# Offline deployment runbook

This runbook covers both air-gapped delivery paths for the Ubuntu target with two
NVIDIA H200 GPUs (2×H200 baseline), Docker Engine, the Compose v2 plugin, NVIDIA
driver R580 or newer (CUDA 13.x baseline), and the NVIDIA Container Toolkit.

- **Minimal code-only stack package (recommended).** `scripts/package_stack.py`
  reproducibly builds a tiny `asr-server/` folder or archive containing only the
  launcher, canonical `stack.toml`, config templates, an empty `models/`
  directory, and a pre-created `config/secrets.toml`. Docker images and model
  snapshots are expected to already exist on the air-gapped host; the package
  never ships image archives or model weights.
- **Legacy full-image bundle workflow (optional).** The original
  `scripts/build_offline_bundle.py` workflow can still build a self-contained
  bundle with compressed `docker save` image tarballs and checksums for hosts
  that must transfer images as files. It is documented later in this runbook.

The target stack has two long-running Compose services:

- `gateway` — public OpenAI-compatible API (configured by `stack.toml`, default
  `:1111`), browser admin UI at `/admin` plus the `/v1/admin/*` JSON API, ops
  listener bound on host `127.0.0.1:1112` (`/healthz`, `/readyz`, `/metrics`),
  shared state mounted read-write, no Docker socket. It is dual-homed on the
  internal `asr_internal` network and the non-internal `asr_edge` network:
  Docker only publishes host port mappings through a non-internal bridge with a
  gateway, so an internal-only gateway starts healthy but silently gets no
  `ports` mappings.
- `supervisor` — private control plane on the internal `asr_internal` network,
  the only service with `/var/run/docker.sock`; it creates/starts/stops one
  worker container per enabled model from the pinned worker images.

Workers are not Compose services. The supervisor creates them on demand (or
preloads them) with no published host ports, read-only model/state mounts, and
only the GPUs declared in the model manifest. See `docs/supervisor.md` for
lifecycle behavior and the admin/ops endpoints.

## Minimal code-only stack package (recommended)

### 1. Reproducible package layout

Build the package from the repository sources on the connected Linux host:

```sh
python3 scripts/package_stack.py \
  --output dist/asr-stack/asr-server \
  --archive dist/asr-stack/asr-stack-code.tar.gz
```

The package has this exact structure:

| Path | Purpose |
| --- | --- |
| `asr-server/launch_stack.py` | Single launcher: renders runtime configs, verifies existing models and Docker images, sets runtime permissions, starts Compose, and waits for `/readyz`. |
| `asr-server/stack.toml` | Canonical operator config for gateway ports (`api_port = 1111`, `ops_port = 1112`) and `paths.models_dir` (relative to the stack directory by default). |
| `asr-server/templates/gateway.toml` | Gateway config template with `@API_PORT@`/`@OPS_PORT@` and absolute `@STACK_ROOT@` placeholders. |
| `asr-server/templates/supervisor.toml` | Supervisor config template with pinned `[docker.images]` allowlist. |
| `asr-server/templates/models.toml` | Model manifest template; the default enables the four production snapshots listed below and disables the optional templates. |
| `asr-server/templates/compose.runtime.yaml` | Image-only Compose template (`pull_policy: never`) rendered with the configured ports, stack root, and models directory. |
| `asr-server/models/` | Empty directory for existing model snapshot directories. |
| `asr-server/config/secrets.toml` | Pre-created `0600` runtime secrets file with a generated default API key, internal worker token, and `[admin]` bootstrap key. |

`scripts/package_stack.py` is the reproducible source of truth for this layout:

- It copies only `scripts/launch_stack.py`, `stack.toml`, and the four templates.
- It always creates an empty `models/` directory and refuses to replace an
  output directory whose `models/` is non-empty, protecting local snapshots.
- It creates `config/secrets.toml` on the first build with random `[api].keys`,
  `[worker].internal_token`, and `[admin]` label/key values (never printed),
  and preserves an existing `config/secrets.toml` across `--force` rebuilds;
  existing secrets without `[admin]` remain valid and are preserved unchanged.
  Use `--secrets-file PATH` to supply a specific secrets file instead.
  Generated secrets are random, so a byte-identical archive requires the same
  secrets file (or a preserved existing package).
- Archive packing is deterministic for identical package contents: sorted
  members, fixed modes/owners, zero mtimes, and gzip `mtime = 0`. Rebuilding
  with `--force` and unchanged repo sources/secrets produces the same SHA-256.
- `--archive PATH` accepts `.tar.gz`, `.tgz`, or `.tar` and writes one
  top-level `asr-server/` directory. The archive contains no Docker images,
  model weights, runtime state, generated `config/*.toml` overlays (other than
  `secrets.toml`), or `__pycache__`.

Useful options: `--output DIR` (default `dist/asr-stack/asr-server`), `--force`
(replace a non-empty package, preserving `config/secrets.toml`), `--secrets-file
PATH` (copy an operator-provided secrets file), and `--archive PATH`.

### 2. Transfer and extract on the air-gapped target

Copy the small archive and extract it:

```sh
scp dist/asr-stack/asr-stack-code.tar.gz operator@target:/opt/
ssh operator@target
cd /opt
tar -xzf asr-stack-code.tar.gz
cd /opt/asr-server
```

The package is code/config only; transfer model snapshots and Docker images
separately or reuse what is already on the target. When updating an existing
stack, back up `config/secrets.toml` before extracting a newly built archive
and restore it afterward, because the archive includes a `config/secrets.toml`
and extraction would overwrite the target copy. Existing model directories under
`models/` are not removed by extraction of the archive's empty `models/`
directory, but `package_stack.py` refuses to rebuild over non-empty models.

### 3. Existing Docker images and model snapshots

The minimal package expects these images to already be loaded in Docker on the
air-gapped host (no registry pull or local build is attempted):

- `asr-gateway:0.1.0` and `asr-supervisor:0.1.0`
- Worker images for every enabled adapter according to
  `templates/supervisor.toml`: `asr/worker-qwen-hf:0.1.0` (`fihria`/`moulsot`),
  `asr/worker-vllm:0.35.0` (`voxtral-vllm`), and
  `asr/worker-transformers5:0.1.0` (`voxtral-realtime`/`hf-generic`).

`launch_stack.py` checks each required image with `docker image inspect` and
fails with the missing tags before starting Compose. Compose uses
`pull_policy: never`.

Model weights are never in the package. Place complete local Hugging Face
snapshot directories in `asr-server/models/` (the default), or point
`stack.toml` at an existing absolute directory:

```toml
[paths]
models_dir = "/data/models"
```

The default `templates/models.toml` enables:

```text
models/fihria-asr-1.7b/
models/moulsot-0.3/
models/voxtral-realtime-4b/
models/voxtral-realtime-4b-arabic/
```

Disabled model entries are templates and do not require snapshot directories
until enabled. On launch, `launch_stack.py` verifies every enabled model
directory exists and adds read/traverse permissions for container UID `10001`
(`chmod a+rX`-equivalent). Snapshot directory requirements, BF16-only baseline,
and per-adapter files are covered in section 3 of the legacy workflow below
(`params.json`, `tekken.json`, required weight shards, and `enabled = true`
manifest fields).

### 4. Configure ports, models, and API keys

Edit only `stack.toml` to change host ports or the models location:

```toml
[gateway]
api_port = 1111
ops_port = 1112

[paths]
models_dir = "models"
```

`launch_stack.py` renders all port- and path-dependent values from `stack.toml`
into `config/gateway.toml`, `config/supervisor.toml`, `config/models.toml`, and
`compose.runtime.yaml`. Do not edit those generated files directly; edit
`templates/gateway.toml`, `templates/supervisor.toml`, or
`templates/models.toml` for other settings (for example enabling models or
changing GPU reservations), then rerun the launcher. It validates rendered
ports and rejects placeholder leakage.

Bootstrap secrets and the internal worker token live in `config/secrets.toml`
(mode `0600`), which the launcher preserves across launches. On first creation,
both `launch_stack.py` and `package_stack.py` generate random values for a
default API key (`[api].keys`), `[worker].internal_token`, and the `[admin]`
table (`label = "admin"`, random `key`); generated values are stored in the
file and never printed. The `[admin]` key logs in to `/admin` and authorizes
`/v1/admin/*` as `Authorization: Bearer <admin-key>`. Existing
`config/secrets.toml` files are preserved as-is; a file without `[admin]` still
validates and runs, but the admin UI/API remain disabled until you add an
`[admin]` table. Example minimal file:

```toml
[api]
keys = [
  { label = "default", key = "existing-or-new-api-key" },
  { label = "client-b", key = "another-independent-key" },
]

[worker]
internal_token = "existing-or-new-worker-token"

[admin]
label = "admin"
key = "existing-or-new-admin-key"
```

Optional per-key fields in the legacy bootstrap `[api].keys` include
`allowed_models = ["..."]` and `rate_limit_per_minute = 60`. Labels and key
values must be unique and non-empty; generate independent high-entropy values
(for example `secrets.token_urlsafe(48)`), never placeholder values. Keep the
file mode `0600`; on launch as root the launcher sets ownership to UID `10001`
(`chown 10001:10001 config/secrets.toml`, `chmod 600`) and also sets the state
directory ownership/mode. To preserve existing clients, copy the old stack's
`config/secrets.toml` into the new package before first launch (or build with
`--secrets-file`). Keep secrets out of version control and backups encrypted.

After first start, the gateway stores model toggles, API keys, audit history,
and import metadata in `state/control.sqlite3`; `config/models.toml` only seeds
an empty control database and is used for explicit imports from the admin UI.
On first start, `[api].keys` from `secrets.toml` is imported once into an empty
API key table for backwards compatibility and then ignored (with a one-time
notice in the UI). Create and manage keys from `/admin/keys` or `/v1/admin/*`
instead of editing `[api].keys`; `[worker].internal_token` and the `[admin]`
bootstrap key remain in `secrets.toml`.

Verify the package without writing runtime files or launching:

```sh
python3 launch_stack.py --verify-only
```

This validates `stack.toml`, renders all templates, checks for unexpanded
placeholders and port mismatches, and verifies enabled model snapshot
directories. Image availability is checked during the real launch.

### 5. Launch, operations, and backups

Run the launcher as root (required to set state/secrets ownership and model
permissions):

```sh
sudo python3 /opt/asr-server/launch_stack.py
```

The launcher renders `config/gateway.toml`, `config/supervisor.toml`,
`config/models.toml`, `compose.runtime.yaml`, preserves/generates
`config/secrets.toml`, checks required Docker images, starts only `gateway` and
`supervisor` with `docker compose ... up -d --no-build gateway supervisor`, and
waits for `http://127.0.0.1:<ops_port>/readyz` (default timeout 300 s;
`--timeout` overrides). With the default `stack.toml`:

```text
Public API: http://127.0.0.1:1111/v1
Admin UI / API: http://127.0.0.1:1111/admin (and /v1/admin)
Ops readiness/metrics: http://127.0.0.1:1112/readyz
```

Use the configured API key for requests:

```sh
export ASR_API_KEY='...from config/secrets.toml...'
curl -s -H "Authorization: Bearer $ASR_API_KEY"   http://127.0.0.1:1111/v1/models
curl -s http://127.0.0.1:1112/healthz
curl -s http://127.0.0.1:1112/readyz
curl -s http://127.0.0.1:1112/metrics
```

To add or rotate an API key managed by the control plane, use `/admin/keys`
(shown once) or the `/v1/admin/keys` API; no gateway restart is required. If
`[worker].internal_token` changes in `config/secrets.toml`, restart both
gateway and supervisor so new workers receive the matching token. Restarting
the gateway reloads the `[admin]` bootstrap key and invalidates in-memory admin
UI sessions:

```sh
sudo docker compose --project-directory /opt/asr-server \
  -f /opt/asr-server/compose.runtime.yaml restart gateway
```

Manage the stack with direct Compose commands:

```sh
docker compose --project-directory /opt/asr-server \
  -f /opt/asr-server/compose.runtime.yaml ps --all
docker compose --project-directory /opt/asr-server \
  -f /opt/asr-server/compose.runtime.yaml logs --tail 200 --no-color gateway supervisor
docker compose --project-directory /opt/asr-server \
  -f /opt/asr-server/compose.runtime.yaml down --timeout 30
```

The services use `restart: unless-stopped`; enable Docker at boot. If a port is
already bound, edit only `stack.toml` ports and rerun `launch_stack.py` (do not
edit `compose.runtime.yaml` or `config/gateway.toml` by hand).

### Updating an existing stack on the air-gapped target

Docker images do not contain the launcher, templates, or `stack.toml`. Updating
images alone is sufficient only when the change is limited to application code
under `src/` or `docker/`. When a release changes `scripts/launch_stack.py` or
anything under `templates/`, also update the code-only package files on the
target; otherwise the old launcher keeps rendering the old runtime configs.

On the connected build host, rebuild the package archive after updating the
repository:

```sh
python3 scripts/package_stack.py --force \
  --archive dist/asr-stack/asr-stack-code.tar.gz
```

Transfer the archive and the changed image tarballs, then on the target install
only the code/template files into the existing stack root instead of extracting
the archive over it (extracting would overwrite `config/secrets.toml`):

```sh
rm -rf /tmp/asr-package-update
mkdir -p /tmp/asr-package-update
tar -xzf /path/to/asr-stack-code.tar.gz -C /tmp/asr-package-update

sudo cp /tmp/asr-package-update/asr-server/launch_stack.py /data/stack/asr/launch_stack.py
sudo cp /tmp/asr-package-update/asr-server/templates/* /data/stack/asr/templates/

sudo python3 /data/stack/asr/launch_stack.py --verify-only
sudo python3 /data/stack/asr/launch_stack.py
```

Keep the target's existing `config/secrets.toml`, `stack.toml`, `models/`, and
`state/`. The launcher regenerates `compose.runtime.yaml` and `config/*.toml`
from `stack.toml` and `templates/`. It also verifies that the rendered Compose
template attaches the gateway to `asr_edge` and, after `docker compose up`,
checks that host ports are actually published before waiting on `/readyz`, so a
stale template fails immediately instead of timing out. Shared state is
under `state/` in the stack directory (`<stack-root>/state`, owned
`10001:10001`, mode `0750`); job retention, `/metrics`, `/v1/admin`, logs, and
backup guidance in section 6 of the legacy workflow apply with these new paths.
For a small backup, stop the stack and archive `state/`, `config/secrets.toml`,
`stack.toml`, and `templates/` (keep secrets mode `0600` and store them
separately); model weights and Docker images are not part of the backup.

### 6. Admin UI, key rotation, model imports, and network security

The gateway serves a server-rendered admin UI at `/admin` for operators with
the `[admin]` bootstrap key. Log in with that key; sessions are in-memory
(restarting the gateway logs everyone out), cookies are HttpOnly/SameSite,
mutating forms are CSRF-protected, and failed logins are rate-limited per
client IP. The UI includes Overview, Models, API Keys, Jobs, Errors, Audit,
and API Reference pages; the same operations are available as the documented
`/v1/admin/*` JSON API with `Authorization: Bearer <admin-key>`. The API
Reference page is public at `/admin/catalog` (aliases `/catalog`,
`/admin/api-reference`, `/api-reference`) and needs no login or admin key; it
covers the public gateway API, `/v1/admin`, ops endpoints, and read-only
supervisor/worker internal contract summaries with copyable curl examples.
Public FastAPI docs endpoints (`/docs`, `/redoc`, `/openapi.json`) are disabled
by default (`expose_docs = false`).

- **Models and imports:** the control database is authoritative for enable
  and disable toggles. Enabling validates the complete manifest and starts the
  worker when `preload = true` (otherwise lazily); disabling drains active and
  queued work before stopping the worker, and force-stop cancels queued/running
  jobs. The Models page validates, previews, and applies a pasted/uploaded
  manifest with previewed merge by model ID: new definitions are added, changed
  fields are updated, UI toggles are preserved unless preview explicitly
  applies them, and definitions missing from the TOML are retained and flagged
  "not in TOML" (never auto-deleted). Invalid changes are blocked. Changed
  specs for enabled models drain, stop, sync, and recreate workers. The gateway
  pushes the validated catalog to the authenticated internal supervisor sync
  endpoint before committing the database; if the supervisor is unavailable the
  request returns `503` and no change is applied, with automatic re-push once
  readiness recovers.
- **API keys:** create keys in `/admin/keys`; the secret `asr_<public_id>_<secret>`
  is shown once and only its hash is stored. Each key has an immutable key ID
  (used for auth, jobs, and rate limits), an editable label, canonical allowed
  models (empty list denies all), rate limit (default 60/min), and optional UTC
  expiry. Rotate a key with a default 24-hour grace period (configurable up to
  7 days, or immediate) so old and new secrets work during the window; end the
  grace window early when clients migrate. Revocation tombstones the key,
  rejects new calls immediately, and drains accepted jobs by default; explicit
  "revoke and cancel jobs" cancels queued/running jobs. Expired keys are
  rejected and retained (never auto-deleted) and logged to the audit log.
  Legacy `[api].keys` entries imported from `secrets.toml` keep their stable
  key IDs when rotated. Label reuse never inherits old jobs because ownership
  uses the immutable key ID with a label snapshot.
- **Jobs and audit:** the Jobs page lists all jobs with filters and supports
  admin cancel/delete only (no retry). The Audit page shows a bounded SQLite
  audit trail (default 90 days and 10,000 rows, configurable via
  `[admin] audit_retention_days` and `audit_max_rows`) for login success/failure,
  logout/logout-all, model mutations/imports, key lifecycle/expiry events, and
  job actions with timestamp, admin label, session ID, target, and outcome.
  Secrets and request bodies are never written to the audit log.
- **TLS and trusted proxies:** the gateway listener is plain HTTP by default
  and has no bundled TLS terminator. Do not expose `/admin` or `/v1/admin` on
  an untrusted network over plain HTTP because the admin login form/API sends
  the `[admin]` key. For remote administration use an SSH tunnel to the
  loopback listener, for example
  `ssh -L 1111:127.0.0.1:1111 operator@target`, or terminate TLS at a
  reverse proxy in front of the gateway. When serving behind HTTPS, set
  `[admin] cookie_secure = true` and list the proxy addresses in
  `[admin] trusted_proxies = ["..."]` in `config/gateway.toml` so the UI uses
  the forwarded client IP for login throttling; otherwise `X-Forwarded-For`
  is ignored. Keep the ops listener on host `127.0.0.1`. A non-loopback plain
  HTTP deployment should only be used on an isolated trusted network and logs
  the login warning; `/admin` and `/v1/admin` responses are `Cache-Control:
  no-store` with a strict `'self'` Content-Security-Policy and vendored HTMX/JS
  assets (no CDN).

Configure optional admin settings in `config/gateway.toml`:

```toml
[admin]
cookie_secure = false
trusted_proxies = []
session_idle_seconds = 1800
session_absolute_seconds = 28800
login_max_failures = 5
login_window_seconds = 900
audit_retention_days = 90
audit_max_rows = 10000

expose_docs = false
```

### 7. Minimal-package release checks

1. **Connected build host:** run `python3 scripts/package_stack.py --force
   --archive dist/asr-stack/asr-stack-code.tar.gz`, confirm the output tree and
   archive match the layout above (tiny archive, empty `models/`,
   `config/secrets.toml` mode `0600` with generated `[admin]`, no
   images/weights/`__pycache__`), and see that a repeated build with
   preserved/supplied secrets has the same SHA-256.
2. **Air-gapped target:** extract, populate `models/` (or set `models_dir`),
   verify required Docker images are loaded, optionally adjust
   `config/secrets.toml` before first launch, run `python3 launch_stack.py
   --verify-only`, then `sudo python3 launch_stack.py`. Confirm `/readyz`,
   `/metrics`, admin UI login at `/admin` with the generated `[admin]` key,
   preview/apply of a model import, key creation and rotation, an authenticated
   transcription request, reboot recovery, and key rotation without internet
   access.

## Legacy full-image bundle workflow (optional)

The remainder of this runbook documents the self-contained full-image bundle
path using `scripts/build_offline_bundle.py`, `compose.prod.yaml`, image
tarballs, and its verification/preflight scripts. Use it only when images must
be transferred as archives instead of already being present on the target.

### 1. Build the offline bundle on a connected Linux host

Prerequisites on the connected build machine:

- Linux x86_64 with Docker Engine and BuildKit/buildx, plus network access to
  Docker Hub, PyPI, and `download.pytorch.org`.
- This repository checkout at the release commit (Python 3.12+ is needed for
  the bundle scripts; the repository tests use Python 3.12 and `uv`).
- No model weights or secrets are needed to build images.

Build the five pinned production images (`gateway`, `supervisor`,
`worker-qwen-hf`, `worker-vllm`, `worker-transformers5`), export each with
`docker save | gzip`, assemble the bundle, verify it, and optionally pack an
archive:

```sh
python3 scripts/build_offline_bundle.py \
  --output dist/asr-offline-bundle \
  --archive dist/asr-offline-bundle.tar.gz
```

Useful options:

- `--output DIR` — configurable output directory (default
  `dist/asr-offline-bundle`). A non-empty existing directory requires
  `--force` to replace it.
- `--version LABEL` — bundle metadata version label (defaults to the project
  version).
- `--archive PATH` — additionally create and verify a `.tar.gz`/`.tgz`/`.tar`
  archive with one top-level `asr-offline-bundle/` directory.
- `--dry-run` — validate the source tree and print the exact Docker build/export
  plan and bundle layout without invoking Docker or writing files.

Image exports and bundle archive packing use fast gzip compression (level 1) and print
progress, including the current image, bytes read/compressed, and elapsed time. Exporting the
multi-gigabyte worker images is CPU-bound and can still take several minutes; run the build in a
persistent terminal (for example `tmux`) and let it finish rather than interrupting it.

The resulting bundle layout is verified and checksummed:

| Path | Purpose |
| --- | --- |
| `compose.yaml` | Production Compose file (image-only, `pull_policy: never`, gateway + supervisor, restart `unless-stopped`, healthchecks, public `8080` and localhost `127.0.0.1:9090` mappings). |
| `images/*.tar.gz` | Compressed `docker save` tarballs for all five pinned images. |
| `config/*.example.toml` | Example gateway, supervisor, model manifest (all templates disabled), and secrets files with placeholders. Concrete `*.toml` files, real secrets, runtime state, and model weights are forbidden. |
| `scripts/` | Preflight, image loader, start/stop/status/logs, bundle verification, stack verification, GPU smoke (`smoke_models.py`), load/concurrency (`load_test.py`), and worker acceptance scripts. |
| `fixtures/audio/` | Small bundled 16 kHz mono WAV speech fixtures (`en.wav`, `fr.wav`, `ar.wav`), `manifest.json`, and `PROVENANCE.md` for offline smoke/load checks with per-model override support. |
| `lib/` | Pure-stdlib deployment and shared manifest-validator modules copied for the target host; no gateway pydantic dependencies are needed for preflight. |
| `docs/` | This runbook, worker/supervisor docs, and ADRs. |
| `bundle-manifest.json` | Bundle version, image metadata, and per-file SHA-256/size records. |
| `SHA256SUMS` | SHA-256 checksums for every file in the bundle (including `bundle-manifest.json`). |

The builder rejects attempts to assemble weights (`.safetensors`, `.gguf`,
etc.), concrete secrets/config files, state directories, or symlinks.

#### 1.1 Pinned images, lockfiles, and rebuilding with alternate pins

Each `docker/*.Dockerfile` pins its base image by digest (or version + digest
for `vllm/vllm-openai:v0.35.0`), direct runtime package versions, and installs
from the reproducible transitive constraints in
`docker/lockfiles/<image>.txt`. Generated files are built with
`uv pip compile` for the image's Python version and platform and are copied
to `/tmp/constraints.txt` during the build. Python-built images run non-root
(gateway UID `10001`; qwen-hf and transformers5 workers UID `10001`; vLLM uses
its non-root `vllm` user). The supervisor intentionally remains root because
it needs the host Docker socket; it is the only service with that socket.
Every image has a `HEALTHCHECK` and `.dockerignore` excludes VCS files, local
state, secrets, caches, tests, and model weights.

Baseline runtime pins:

- `worker-vllm`: `vllm/vllm-openai:v0.35.0` (CUDA 13.2, Python 3.14) +
  `mistral-common[audio]==1.13.1`.
- `worker-qwen-hf`: Python 3.12 + `torch==2.9.1+cu130` +
  `qwen-asr==0.0.6` + `transformers==4.57.6` (no vLLM).
- `worker-transformers5`: Python 3.12 + `torch==2.9.1+cu130` +
  `transformers==5.27.1` + `mistral-common[audio]==1.13.1` +
  `accelerate==1.16.0` (no vLLM).
- `gateway`/`supervisor`: Python 3.12 slim-bookworm pinned digest,
  `onnxruntime==1.32.0` (gateway CPU VAD), pinned FastAPI/Pydantic/Uvicorn/HTTPX
  versions.

**R580+/CUDA 13 baseline:** the target host preflight enforces NVIDIA driver
R580 or newer and CUDA 13.x (the vLLM v0.35.0 image is CUDA 13.2; the Python
workers use CUDA 13.x PyTorch wheels). Prefer upgrading the target driver to
R580+ if it is older. If that is not possible and you must rebuild for a
different driver, do it on the connected build host before bundling:

1. Adjust the PyTorch CUDA wheel index/tag (`cu130` → the wheel tag compatible
   with the target driver) in `docker/worker-qwen-hf.Dockerfile` and
   `docker/worker-transformers5.Dockerfile`, and adjust the pinned
   `vllm/vllm-openai` release tag/digest in `docker/worker-vllm.Dockerfile` to
   a vLLM release whose CUDA runtime supports that driver. Keep all direct
   version pins and the Dockerfile build-time assertions in sync.
2. Regenerate each affected lockfile from the same direct requirements with
   `uv pip compile`, for example:

   ```sh
   uv pip compile --python-version 3.12 \
     --python-platform x86_64-unknown-linux-gnu --no-header --no-annotate \
     <direct-requirements> -o docker/lockfiles/worker-qwen-hf.txt
   ```

   Use the Python version shown in each lockfile header (`3.12` for Python-built
   images; `3.14` for `worker-vllm`). Keep the lockfile header and direct
   pins documented.
3. Update any repository tests that assert the old pins, then run
   `uv run pytest`, `uv run mypy`, and `uv run ruff check .` on the connected
   machine.
4. Rebuild the bundle with `scripts/build_offline_bundle.py`. Note that default
   preflight is fail-closed to the documented R580+/CUDA 13.x baseline; an
   intentional alternate baseline is a project change that must also update the
   baseline constants in `src/asr_deploy/preflight.py`
   (`REQUIRED_DRIVER_MAJOR`, `REQUIRED_CUDA_MAJOR`) and its tests, and be
   validated on real GPUs. Older drivers are not supported by default.

### 2. Transfer the bundle to the air-gapped target

Copy either the verified directory tree or the archive over approved media or an
internal transfer path. For example:

```sh
scp dist/asr-offline-bundle.tar.gz operator@target:/opt/
ssh operator@target
cd /opt
tar -xzf asr-offline-bundle.tar.gz
cd asr-offline-bundle
```

Verify the bundle layout, checksums, and archive member safety before using it:

```sh
python3 scripts/verify_bundle.py --bundle-dir .
# If you copied the archive as well:
python3 scripts/verify_bundle.py --bundle-dir . --archive /opt/asr-offline-bundle.tar.gz
# Independent check if desired:
sha256sum -c SHA256SUMS
```

`verify_bundle.py` fails if any file checksum mismatches, a file is missing or
unlisted, an image archive is not gzip-compressed, or forbidden state/secret/
weight files are present. Model snapshots are copied separately (step 3) and
must never be placed inside the bundle. Run this pristine check before step 4;
after you copy concrete `config/*.toml` overlays into the extracted bundle, use
`scripts/verify_bundle.py --bundle-dir . --allow-operator-configs` (the target
load/start scripts automatically use the same verification mode). It ignores
only those four operator config overlays while still verifying every bundled
file, image checksum, and exclusion rule.

### 3. Prepare complete offline Hugging Face snapshots on a connected machine

On a connected machine with access to Hugging Face, download each model to a
real directory (not a cache symlink). For reproducible releases, pin the model
revision commit and keep the entire snapshot directory including all safetensors
shards and index files:

```sh
# Examples; confirm the exact repository/revision for your approved release.
hf download fihriaLab/fihrIA-ASR-0.6B --revision <commit> --local-dir /srv/models/fihria-asr-0.6b
hf download fihriaLab/fihrIA-ASR-1.7B --revision <commit> --local-dir /srv/models/fihria-asr-1.7b
hf download atlasia/moulsot.v0.3 --revision <commit> --local-dir /srv/models/moulsot-0.3
hf download mistralai/Voxtral-Mini-3B-2507 --revision <commit> --local-dir /srv/models/voxtral-mini-3b
hf download mistralai/Voxtral-Small-24B-2507 --revision <commit> --local-dir /srv/models/voxtral-small-24b
hf download mistralai/Voxtral-Mini-4B-Realtime-2602 --revision <commit> --local-dir /srv/models/voxtral-realtime-4b
hf download mistralai/Voxtral-Mini-4B-Realtime-Arabic --revision <commit> --local-dir /srv/models/voxtral-realtime-4b-arabic
```

Copy the completed directories to the target under `/models` (the Compose
`/models:/models:ro` mount makes the same absolute path visible to gateway,
supervisor, and workers):

```sh
rsync -a /srv/models/ target:/models/
# Ensure the container UID (10001) can traverse and read every file:
ssh target 'sudo chmod -R a+rX /models'
```

#### Required snapshot contents and BF16-only baseline

The workers validate snapshots read-only at startup and return a non-retryable
`invalid_snapshot` error on missing/unreadable/malformed files. Preflight also
validates the required filenames for enabled models using the shared manifest
validator. Keep these complete contents:

- **`fihria` (fihrIA-ASR 0.6B / 1.7B) and `moulsot` (MoulSot v0.3):**
  `config.json`, `generation_config.json`, `preprocessor_config.json`,
  `tokenizer_config.json`, `tokenizer.json`, `vocab.json`, `merges.txt`,
  `special_tokens_map.json`, `chat_template.json`, BF16 `.safetensors` weights
  (`model.safetensors`, or `model.safetensors.index.json` with every referenced
  shard), and for `moulsot` also `added_tokens.json`. The config must be a
  `qwen3_asr` / `Qwen3ASRForConditionalGeneration` configuration declaring
  BF16, and tokenizer JSON files must be valid objects with the expected
  vocab/merges and EOS token metadata.
- **`voxtral-vllm` (Voxtral Mini 3B 2507 / Small 24B 2507):** required
  `config.json`, `params.json`, `tekken.json`, and BF16 `.safetensors` weights
  (`consolidated.safetensors`, `consolidated*.safetensors` shards/index, or
  `model.safetensors` / `model.safetensors.index.json`). Optional
  `preprocessor_config.json` (16 kHz sampling, 30 s chunk length) and
  `generation_config.json` are validated when present. `config.json` must have
  `model_type = "voxtral"` with `VoxtralForConditionalGeneration` in
  `architectures` and declare `torch_dtype`/`dtype` `bfloat16`/`bf16`;
  `params.json` must define a positive `max_position_embeddings` (and valid
  `vocab_size` when present); `tekken.json` must contain a non-empty `vocab`,
  `config` object, and 16 kHz audio metadata when present.
- **`voxtral-realtime` (Voxtral Realtime 4B 2602 and Arabic fine-tune):**
  required `config.json`, `params.json`, `tekken.json`, and BF16
  `model.safetensors` or `model.safetensors.index.json` with all shards.
  Optional `generation_config.json` and `processor_config.json` are validated
  when present. `config.json` must identify `model_type = "voxtral_realtime"`
  with `VoxtralRealtimeForConditionalGeneration` in `architectures`, declare
  BF16 (`dtype` or `torch_dtype`), and include `text_config`/`audio_config`
  objects (positive `vocab_size` when declared). `params.json` must define a
  positive `vocab_size` and `model_max_length` (or `max_model_length`);
  `tekken.json` must have non-empty `vocab`, a `config` object, an `audio`
  object with `sampling_rate = 16000`, and consistent encoding metadata when
  present (`num_mel_bins = 128`, `hop_length = 160`, `window_size = 400`).
  `processor_config.json` when present must use
  `VoxtralRealtimeProcessor` and 16 kHz / 128 mel / hop 160 / window 400.
- **`hf-generic` (other supported Hugging Face ASR snapshots):**
  `config.json`, at least one of `tokenizer.json`, `tokenizer_config.json`,
  `processor_config.json`, or `preprocessor_config.json`, and
  `safetensors` weights in BF16, F16, or F32. Supported architectures are
  listed in `docs/worker-transformers5.md`; custom `auto_map` code is rejected
  unless explicitly opted in with `adapter_options.trust_local_code = true`
  and the local Python files are present inside the snapshot directory.

**BF16 only:** the production baseline uses BF16 snapshots. GGUF, FP8-only,
INT8/quantized, or FP16-only conversions are not supported for
`fihria`/`moulsot`/`voxtral-vllm`/`voxtral-realtime` (the only allowed non-BF16
tensor in `voxtral-vllm` is the documented F32 audio positional embedding
exception). Do not rely on runtime downloads: the images set
`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, and `local_files_only=True`.
Snapshots and their files must be readable by container UID `10001` (`a+rX` or
owned by `10001`). If a snapshot must live outside `/models`, add the same
absolute read-only bind mount to both `gateway` and `supervisor` in
`compose.yaml`; paths in the manifest are host absolute paths and must match
inside the containers.

### 4. Prepare configs, secrets, manifest, and state on the target

```sh
cd /opt/asr-offline-bundle
sudo cp config/gateway.example.toml config/gateway.toml
sudo cp config/supervisor.example.toml config/supervisor.toml
sudo cp config/models.example.toml config/models.toml
sudo cp config/secrets.example.toml config/secrets.toml
sudo chown 10001:10001 config/secrets.toml
sudo chmod 600 config/secrets.toml
```

The example manifest contains disabled templates for `fake-echo`,
`fihria-asr-0.6b`, `fihria-asr-1.7b`, `moulsot-0.3`, `voxtral-mini-3b`,
`voxtral-small-24b`, `voxtral-realtime-4b`, and `voxtral-realtime-4b-arabic`.
Disabled templates ignore path/snapshot requirements so the file loads before
weights are copied. To enable a model, edit `config/models.toml`:

```toml
[[models]]
id = "fihria-asr-0.6b"
enabled = true                  # was false
adapter = "fihria"
path = "/models/fihria-asr-0.6b" # absolute host/container path to the snapshot
gpu_ids = [0]                   # GPU index(es) visible via nvidia-smi
gpu_memory_utilization = 0.15   # fractional GPU reservation on each listed GPU
tensor_parallel_size = 1        # must equal len(gpu_ids) when gpu_ids is set
# ...remaining template fields...
```

GPU placement and reservations:

- `gpu_ids = [0]` places a model on GPU 0; `[1]` on GPU 1; `[0, 1]` spans both
  GPUs and requires `tensor_parallel_size = 2`.
- The supervisor requests exactly those GPU IDs through Docker
  `DeviceRequests` (driver `nvidia`) and restricts `NVIDIA_VISIBLE_DEVICES`.
- `gpu_memory_utilization` is a fraction of each listed GPU's memory reserved
  for that enabled model (passed to PyTorch per-process memory fraction for
  Python workers and vLLM `--gpu-memory-utilization`). Per-GPU reservations
  across all enabled models must sum to at most `1.0`; the shared validator
  fails otherwise unless `allow_gpu_oversubscription = true`, which turns the
  error into a startup/preflight warning. Leave headroom for CUDA context and
  activations.
- Examples: on GPU 0, `fihria-asr-0.6b` (0.15) + `fihria-asr-1.7b` (0.20) +
  `moulsot-0.3` (0.20) + `voxtral-mini-3b` (0.25) = 0.80. Voxtral Small 24B
  fits on one H200 with `gpu_ids = [0]`, `tensor_parallel_size = 1`, and
  roughly 0.55–0.70; to span both GPUs use `gpu_ids = [0, 1]`,
  `tensor_parallel_size = 2`, and lower per-GPU utilization (for example
  0.35–0.45 each). Distribute models across GPU 0/1 to use both cards.
- `preload = true` starts the worker when the supervisor starts and keeps it
  warm (not idle-unloaded); `preload = false` starts it lazily on first request
  and unloads it after `idle_ttl_seconds` (default 900) with no active leases.
  Keep `idle_ttl_seconds` and `chunk_max_seconds` aligned with worker memory and
  context limits.
- Keep `[docker.images]` in `config/supervisor.toml` pinned to the bundled
  worker image tags: `fihria`/`moulsot` → `asr/worker-qwen-hf:0.1.0`,
  `voxtral-vllm` → `asr/worker-vllm:0.35.0`, `voxtral-realtime`/`hf-generic`
  → `asr/worker-transformers5:0.1.0`. The fake adapter's image is not in the
  production bundle; do not enable `fake-echo` on the air-gapped target.

Secrets and API keys (`config/secrets.toml`):

- Generate independent high-entropy values (for example 48-byte URL-safe tokens)
  for every `[api].keys[].key`, `[worker].internal_token`, and optional
  `[admin].key`; never reuse the example placeholder values. Preflight rejects
  `replace-me...` placeholders, duplicate labels/values, empty keys/tokens, and
  unknown `allowed_models` references.
- `[api].keys` entries require a non-empty `label`, `key`, optional
  `allowed_models` (model IDs/aliases), and optional `rate_limit_per_minute`
  (default 60). Labels appear in logs/metrics and errors; key values do not.
- The optional `[admin]` key enables `/v1/admin/*`; keep it disabled if no admin
  access is needed. `[worker].internal_token` protects supervisor/worker
  internal calls and must be identical for every service (the shared secrets
  file is mounted read-only into gateway and supervisor; the supervisor passes
  it to workers as an environment variable).
- The secrets file is bind-mounted read-only and never baked into images. On
  the host it must be owned by UID `10001` (the gateway user) and mode `0600`,
  with no group/world permissions. If the gateway cannot read it, startup and
  preflight fail with the exact `chown`/`chmod` commands.

Prepare the shared state directory (owned by gateway UID `10001`, writable by
the gateway and read-only for supervisor/workers):

```sh
sudo install -d -o 10001 -g 10001 -m 0750 /var/lib/asr
sudo install -d -m 0755 /models
sudo chown -R 10001:10001 /var/lib/asr   # only if fixing old state ownership
```

`scripts/start_stack.py` also creates the configured `[state]` directory and
checks ownership/mode; if it cannot apply a needed change without root it tells
you the exact `sudo install`/`chown`/`chmod` command to run. If you change the
`[state] directory` from `/var/lib/asr`, update the gateway/supervisor state
bind mounts in `compose.yaml` (and the supervisor/worker host path contract)
to use the same absolute path.

### 5. Preflight, load images, and start the stack

Run preflight first. It is read-only (no host modification; only an ephemeral
local port-bind availability check) and reports one actionable line per check,
exiting non-zero if any check fails:

```sh
python3 scripts/preflight.py --bundle-dir /opt/asr-offline-bundle
```

Checks performed:

- Ubuntu host (`/etc/os-release` `ID=ubuntu`).
- NVIDIA driver active version >= R580 and reported CUDA 13.x baseline.
- Docker Engine reachable and Compose v2 plugin available.
- NVIDIA Container Toolkit CLI and `nvidia` runtime registered in Docker
  (`docker info` `Runtimes`).
- Visible NVIDIA GPU count >= expected (default 2; change with
  `--expected-gpus N` when a host intentionally has fewer/more GPUs).
- Free disk space on the shared state path and Docker root directory (default
  minimum 50 GiB; change with `--min-free-disk-gb N`).
- TCP bindability of the public API port on `0.0.0.0` and ops port on
  `127.0.0.1` (defaults 8080/9090 from gateway config).
- Gateway/supervisor config parsing and shared state directory consistency.
- Model manifest validation through the shared pure-stdlib validator
  (`asr_gateway.manifest`): known adapters/fields, enabled model absolute
  snapshot directories with required adapter files, GPU layout/tensor
  parallelism, and per-GPU reservation totals (with oversubscription warning
  when explicitly allowed). Disabled templates are ignored.
- Enabled models' adapter image allowlist entries are pinned and present in the
  bundle.
- `config/secrets.toml` presence, regular-file ownership UID `10001`, mode with
  no group/world access, and valid non-placeholder keys/tokens and model
  references.

Useful preflight options:

- `--manifest PATH` — validate a manifest outside `<bundle>/config/models.toml`.
- `--expected-gpus N` — expected minimum visible GPU count.
- `--min-free-disk-gb N` — disk threshold.
- `--expected-secrets-uid UID` — expected secrets owner (default `10001`).
- `--dry-run` — simulate a healthy Ubuntu/Docker/R580/GPU/runtime host and
  permissions, while still reading the real bundle configs, manifest, enabled
  snapshot files, and secrets content. This lets you exercise config/manifest/
  placeholder validation on a connected build machine without Docker or a GPU.
  It does not replace the real preflight on the target.

Load all verified image tarballs (checksums are re-verified first, then each
archive is loaded with `docker load` and its expected tag confirmed):

```sh
sudo python3 scripts/load_images.py --bundle-dir /opt/asr-offline-bundle
# or, if your operator user is in the docker group:
python3 scripts/load_images.py --bundle-dir /opt/asr-offline-bundle
```

`load_images.py --verify-only` checks layout/checksums without Docker;
`--dry-run` verifies and prints the `docker load` commands without loading.

Start only gateway and supervisor through Compose, prepare the state directory,
and wait for gateway readiness:

```sh
sudo python3 scripts/start_stack.py --bundle-dir /opt/asr-offline-bundle
```

`start_stack.py` verifies the gateway/supervisor images are loaded, runs:

```sh
docker compose --project-directory /opt/asr-offline-bundle \
  -f /opt/asr-offline-bundle/compose.yaml \
  up -d --no-build gateway supervisor
```

and then polls `http://127.0.0.1:9090/readyz` until HTTP 200 (default timeout
300 s; `--timeout`/`--poll-interval`/`--ops-url` override). Readiness includes
the gateway state directory, SQLite job database, model manifest reload, and
supervisor control-plane readiness. Compose `pull_policy: never` ensures no
registry access is attempted. On success it prints the API/ops URLs and next
status/log commands.

Check status and logs:

```sh
python3 scripts/status_stack.py --bundle-dir /opt/asr-offline-bundle
python3 scripts/logs_stack.py --bundle-dir /opt/asr-offline-bundle --tail 200
python3 scripts/logs_stack.py --bundle-dir /opt/asr-offline-bundle --follow
```

Equivalent direct Compose commands work too (run from the bundle directory or
pass `--project-directory` so relative `./config/...` mounts resolve):

```sh
docker compose --project-directory /opt/asr-offline-bundle \
  -f /opt/asr-offline-bundle/compose.yaml ps --all
docker compose --project-directory /opt/asr-offline-bundle \
  -f /opt/asr-offline-bundle/compose.yaml logs --tail 200 --no-color gateway supervisor
docker compose --project-directory /opt/asr-offline-bundle \
  -f /opt/asr-offline-bundle/compose.yaml up -d --no-build gateway supervisor
docker compose --project-directory /opt/asr-offline-bundle \
  -f /opt/asr-offline-bundle/compose.yaml down --timeout 30
```

Stop gracefully with:

```sh
sudo python3 scripts/stop_stack.py --bundle-dir /opt/asr-offline-bundle
```

This runs `docker compose ... down --timeout 30`. Gateway and supervisor stop,
and the supervisor's graceful shutdown removes its managed worker containers.
Shared state under `/var/lib/asr`, configs, secrets, model snapshots, and
loaded images are preserved. Direct `docker compose down` writes the same
result.

Restart after a host reboot: enable Docker at boot (`sudo systemctl enable
--now docker`). The Compose services use `restart: unless-stopped`, so Docker
restarts gateway and supervisor after a reboot; supervisor startup reaps orphan
managed workers for the stack and recreates preload/lazy workers as needed.
Verify with `scripts/status_stack.py` after reboot. If the stack was explicitly
stopped with `stop_stack.py` (`docker compose down` removes the containers),
start it again with `scripts/start_stack.py`.

#### GPU smoke and load checks

After the stack is ready with real model weights, run the bundled GPU smoke and
load checks through the public gateway API. They run offline, require only
Python 3.12 standard library modules from the bundle, and never need `/v1/admin`
access. Pass the API key with `ASR_API_KEY` (or `--api-key`); keys are never
printed.

`scripts/smoke_models.py` discovers enabled models from authenticated
`GET /v1/models` (or `--manifest /opt/asr-offline-bundle/config/models.toml`),
selects a bundled fixture compatible with each model's declared `languages`
(English, French, Arabic/Darija), and for each model checks `verbose_json`
(non-empty transcript and language, monotonic segments within the reported
duration), `srt`, and `vtt` responses:

```sh
export ASR_API_KEY='...from config/secrets.toml...'
# Use plain python3 for smoke: sudo's default env_reset would drop ASR_API_KEY,
# and the public low port is not used for gateway API access.
python3 scripts/smoke_models.py \
  --base-url http://127.0.0.1:8080
# Limit to selected models/aliases (repeatable):
python3 scripts/smoke_models.py --model fihria-asr-0.6b --model voxtral-mini-3b
# Use the manifest instead of GET /v1/models, or override a fixture per model:
python3 scripts/smoke_models.py --manifest config/models.toml \
  --fixture fihria-asr-0.6b=ary:/paths/to/darija.wav
```

Useful smoke options are `--base-url` (default `http://127.0.0.1:8080`),
`--api-key`, repeatable `--model`, `--manifest`, repeatable
`--fixture MODEL=[LANG:]PATH` (the language hint must be declared by the model),
`--fixtures-dir` (default `<bundle>/fixtures/audio`), and `--timeout` (default
300 s). It reports per-model `[PASS]`/`[FAIL]` status with request timings and a
summary, and exits non-zero if any model fails. Fixture provenance and hashes
are in `fixtures/audio/PROVENANCE.md`; use a dialect-specific override such as
`--fixture fihria-asr-0.6b=ary:/path/to/darija.wav` when evaluating Arabic vs
Darija separately.

`scripts/load_test.py` mixes concurrent synchronous transcriptions with
asynchronous jobs (polled to completion, with an optional deterministic subset
cancelled), reports success/error/cancelled counts, p50/p95/p99/mean latency,
job queue and processing times, and throughput, and exits non-zero when failure
thresholds are exceeded. Defaults are conservative: concurrency `2`, `10`
requests, 70% sync / 30% async, 0% cancellation, 120 s request timeout, 600 s
job timeout, 0.5 s poll interval, and zero errors allowed:

```sh
python3 scripts/load_test.py \
  --base-url http://127.0.0.1:8080 \
  --concurrency 4 --duration 120 \
  --sync-percent 70 --cancel-percent 10 \
  --max-error-rate 0.01 --max-p95-ms 5000 --min-throughput 0.5
```

Key load options: `--base-url`, `--api-key`, repeatable `--model`, repeatable
`--fixture MODEL=[LANG:]PATH`, `--fixtures-dir`, `--concurrency`,
`--requests` or `--duration` (mutually exclusive), `--sync-percent`,
`--cancel-percent`, `--timeout`, `--job-timeout`, `--poll-interval`,
`--max-error-rate`, optional `--max-p50-ms`/`--max-p95-ms`/`--max-p99-ms`,
and `--min-throughput`. Both scripts support `--help`, validate options
strictly, and use bounded request/job timeouts. Default tests exercise the
non-network validation, selection, metrics, and error/redaction logic with fake
transports and no GPU or weights; real execution on the target host with real
models is a documented release check (section 8).

### 6. Logs, metrics, admin API, retention, and backups

#### Logs

Gateway, supervisor, and workers emit structured JSON lines on stdout with
timestamps, levels, `component`, `request_id`, `model_id`, `job_id`,
`worker_id`, status codes, durations, and error codes where applicable. API key
labels (not values), internal tokens, audio bytes, and transcripts are not
logged.

- Stack logs: `scripts/logs_stack.py --bundle-dir <bundle> --tail 200`
  (`--follow`, `--since 30m`, `--timestamps`, optional service names
  `gateway`/`supervisor`).
- Direct Compose logs: `docker compose --project-directory <bundle> -f
  <bundle>/compose.yaml logs --tail 200 --no-color gateway supervisor`.
- Managed worker logs are not Compose services (workers are created by the
  supervisor). List and inspect them by labels:

  ```sh
  docker ps --filter label=asr.managed=true --filter label=asr.stack=stt-server
  docker logs --tail 200 <worker-container>
  ```

- Request-triggered worker acceptance / lifecycle verification with a running
  stack and real weights: `scripts/verify_docker_stack.py --api-key ... --model
  ... --audio ...` (see `docs/supervisor.md`) and `scripts/check_worker_*.py`
  for per-worker GPU acceptance checks.

#### Ops probes and metrics

The ops listener is published only on host `127.0.0.1:9090`:

```sh
curl -s http://127.0.0.1:9090/healthz   # gateway liveness
curl -s http://127.0.0.1:9090/readyz    # state, SQLite DBs, catalog sync, supervisor
curl -s http://127.0.0.1:9090/metrics   # Prometheus text format
```

`/readyz` returns `503` with `status: degraded` and per-check details when any
dependency is unhealthy; Compose gateway/supervisor healthchecks use `/readyz`.
`/metrics` exposes HTTP request counts/latency by endpoint/model/status, queue
depth and in-flight calls, async job counts, worker states, cold starts and
durations, processed chunks, retries, and failures with bounded labels (never
API keys or request/job IDs). Scrape it from localhost or forward it through
your approved monitoring path; do not expose the ops port publicly.

#### Admin UI and API

The browser admin UI is served by the gateway on the public listener at
`/admin` (log in with the `[admin]` bootstrap key from `config/secrets.toml`)
and calls the same service layer as the JSON API under `/v1/admin`. Both are
disabled (`404`) when `[admin]` is absent. The full endpoint contract, schemas,
live model data, and copyable curl examples are available on the public UI API
Reference page at `/admin/catalog` (also `/catalog`, `/admin/api-reference`,
and `/api-reference`) and the admin-authenticated `GET /v1/admin/catalog`;
public FastAPI docs endpoints are disabled unless `expose_docs = true`.

Admin routes are served on the public gateway listener under `/v1/admin` and
require the `[admin]` key from `config/secrets.toml` as
`Authorization: Bearer <admin-key>`. If no admin key is configured, admin
routes return `404`; regular API keys receive `403`; invalid/missing admin
credentials receive `401`.

```sh
export ASR_ADMIN_KEY='...from secrets.toml...'
curl -s -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/overview
curl -s -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/models
curl -s -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/models/catalog
curl -s -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/keys
curl -s -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/jobs
curl -s -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/errors
curl -s -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/audit
curl -s -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/catalog
curl -s -X POST -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/models/voxtral-mini-3b/preload
curl -s -X POST -H "Authorization: Bearer $ASR_ADMIN_KEY" \
  http://127.0.0.1:8080/v1/admin/models/voxtral-mini-3b/unload
```

Admin endpoints include model/worker state (`/v1/admin/models`, aliases
`/workers`/`/state`), single-model status, idempotent preload/unload, model
catalog enable/disable/force-stop, import preview/apply, API key
create/edit/rotate/revoke, admin job cancel/delete, audit/error listing, and
the API catalog. Model mutations and import preview/apply sync the catalog to
the supervisor and return `503` without applying changes when the supervisor
is unavailable; preload/unload return `503` with `Retry-After` when the
supervisor is unavailable or startup fails. See `docs/supervisor.md` for the
full table and per-worker endpoints, and the "Admin UI, key rotation, model
imports, and network security" section above for TLS/SSH-tunnel guidance.

#### Retention

Async job retention is configured in `config/gateway.toml`:

- `[jobs].retention_seconds` (default `604800`, 7 days): terminal job metadata
  and transcripts are eligible for deletion after this period.
- `[jobs].cleanup_interval_seconds` (default `60`): how often cleanup runs.
- `[jobs].max_queued_jobs_per_model` (default `100`): queue backpressure limit.
- `[limits].max_duration_seconds` (default `7200`, 2 hours), and sync limits
  `sync_max_duration_seconds`/`sync_max_wait_seconds` control request resource
  bounds.

Terminal job work directories under `/var/lib/asr/jobs` and request temp audio
under `/var/lib/asr/requests` are removed by gateway cleanup; the SQLite job
store (`/var/lib/asr/jobs.sqlite3`) retains terminal metadata until
`retention_seconds`. Tune retention to balance transcript history against state
disk usage, and monitor free space on the state filesystem.

#### Backups of state and secrets

Back up configuration, secrets, and the shared state directory. Model weights
and loaded Docker images can be recreated/re-copied from their sources and do
not belong in the small state backup; keep the offline bundle archive for
disaster recovery. Secrets should be stored separately from state, encrypted at
rest, and access-restricted.

For a consistent state backup, stop the stack first (recommended):

```sh
sudo python3 scripts/stop_stack.py --bundle-dir /opt/asr-offline-bundle
sudo install -d -m 0700 /backup/asr
sudo tar -C /var/lib/asr -czf /backup/asr/state-$(date +%F).tar.gz .
sudo cp config/gateway.toml config/supervisor.toml config/models.toml \
  config/secrets.toml /backup/asr/
sudo chmod 600 /backup/asr/secrets.toml
sudo python3 scripts/start_stack.py --bundle-dir /opt/asr-offline-bundle
```

For low-downtime backups, use SQLite's online backup for
`/var/lib/asr/jobs.sqlite3` and copy `/var/lib/asr/jobs`/`requests` while
coordinating with workload, or pause requests; offline backup above is
simplest and safest. Restore by stopping the stack, extracting state with
ownership `10001:10001` and mode `0750` (`sudo chown -R 10001:10001
/var/lib/asr`), restoring `config/*.toml` (secrets `chown 10001:10001`, `chmod
600`), running `scripts/verify_bundle.py` if the bundle is new, and starting
with `scripts/start_stack.py`. Verify `/readyz` and a test inference after
restore. The state directory includes the authoritative `control.sqlite3`
(model toggles, managed API keys, audit log) alongside `jobs.sqlite3`; keep
`control.sqlite3` and `-wal`/`-shm` together in backups. Rotate managed API
keys through `/admin/keys` or `/v1/admin/keys` (with an optional grace window)
after any suspected exposure. Rotate the `[admin]` or `[worker].internal_token`
bootstrap values by editing `config/secrets.toml` (maintain `0600`/UID
`10001`) and restarting the stack so gateway, supervisor, and newly created
workers pick up the new internal token; legacy API keys imported by label do
not update from `secrets.toml` after first import.

### 7. Troubleshooting

| Symptom | Action |
| --- | --- |
| `[FAIL] Ubuntu host` | Target must be Ubuntu (`/etc/os-release` `ID=ubuntu`). Use the supported Ubuntu host baseline. |
| `[FAIL] NVIDIA driver/CUDA` | Install/upgrade NVIDIA driver to R580+ with CUDA 13.x baseline, verify `nvidia-smi`, or rebuild worker images with alternate pins on the connected machine (section 1.1). Preflight intentionally fails older drivers by default. |
| `[FAIL] Visible NVIDIA GPUs` | Check `nvidia-smi` on the host, GPU exposure/BIOS/seat assignment, and `--expected-gpus`. For fewer than two GPUs reduce the expected count deliberately. |
| `[FAIL] Docker Engine` (command not found vs daemon unreachable) | Install Docker Engine or start `docker` (`sudo systemctl enable --now docker`); ensure the operator is in the `docker` group or run with sudo; verify `docker version`. |
| `[FAIL] Docker Compose plugin` | Install `docker-compose-plugin` and verify `docker compose version` (v2 plugin, not legacy `docker-compose`). |
| `[FAIL] NVIDIA Container Toolkit/runtime` | Install `nvidia-container-toolkit`, run `sudo nvidia-ctk runtime configure --runtime=docker`, restart Docker, and verify `docker info --format '{{json .Runtimes}}'` lists `nvidia`. |
| `[FAIL] Free disk space` | Run `docker system df`, remove unused images/containers/old state/backups, or adjust `--min-free-disk-gb` only if the host genuinely has enough space for images and retention. |
| Port bind failure (`8080`/`9090`) | Identify the listener with `sudo ss -ltnp 'sport = :8080'` (and `:9090`); stop the old stack/process or update `config/gateway.toml` `[server]`/`[ops]` ports together with the Compose port mappings. |
| `[FAIL] Gateway/Supervisor configuration` | Re-copy examples if needed; keep `[state] directory` absolute and identical in both configs (default `/var/lib/asr`) and required `[manifest]` tables present. |
| `[FAIL] Model manifest` | Shared validator error names the field/model: enabled paths must be absolute readable directories with required adapter snapshot files, `tensor_parallel_size` must equal `len(gpu_ids)`, and per-GPU reservations must be <= 1.0 unless `allow_gpu_oversubscription = true`. Disabled templates are ignored. |
| `[FAIL] Supervisor worker image allowlist` | Keep `[docker.images]` pinned to bundled tags and do not enable an adapter without a bundled image (for example `fake`). Rebuild the bundle if you change pins. |
| `[FAIL] Secrets file` | Copy `config/secrets.example.toml` if missing, replace every placeholder with independent `secrets.token_urlsafe(48)` values, `sudo chown 10001:10001 config/secrets.toml`, `sudo chmod 600 config/secrets.toml`; fix duplicate keys or unknown `allowed_models` references. |
| `invalid_snapshot` in worker logs / `/readyz` 503 | Snapshot is incomplete, wrong format, unreadable, or not BF16. Compare required files per adapter (section 3), ensure all safetensors shards/index exist, configs declare BF16, and UID `10001` can read/traverse the snapshot. Re-run preflight, fix, and let supervisor recreate the worker or restart the stack. |
| Gateway `/readyz` 503 with `control_plane` degraded | Supervisor is unhealthy or a preloaded worker failed. Run `scripts/status_stack.py`, `scripts/logs_stack.py --tail 200`, inspect `docker ps --filter label=asr.managed=true`, and check worker logs/snapshot files. Lazy models do not prevent readiness until requested. |
| `required gateway/supervisor images are not loaded` | Run `scripts/load_images.py --bundle-dir <bundle>` (or `--verify-only` first). Compose uses `pull_policy: never` and will not download images. |
| `docker compose up` fails offline | Run `scripts/verify_bundle.py --bundle-dir <bundle> --allow-operator-configs` to confirm images/checksums while ignoring target config overlays; confirm `compose.yaml` has `pull_policy: never`, check `docker compose ... ps/logs`, and ensure the state directory is writable by UID `10001` (`sudo chown -R 10001:10001 /var/lib/asr`). |
| `bundle verification failed: files not listed in SHA256SUMS` | Run verification before adding configs, or pass `--allow-operator-configs` after copying `config/*.toml` (only those four overlays are ignored; remove any other extra files such as stray `__pycache__` or model snapshots from the bundle directory). |
| State permission/disk errors | Ensure `/var/lib/asr` is owned `10001:10001`, mode `0750`, and the filesystem has free space; gateway creates `jobs.sqlite3`, `jobs/`, and `requests/` there. Never make state world-writable. |
| API `401` / `403` / `404` | Verify the client sends `Authorization: Bearer <api-key>` from `[api].keys`; restricted keys must include the model in `allowed_models`; admin routes need `[admin]` key (otherwise `404`); disabled/unknown model IDs return not found. Check `scripts/logs_stack.py` for the request ID and structured error code. |
| Stack unhealthy after reboot | Ensure Docker service is enabled at boot and containers use `restart: unless-stopped`; check `docker ps`, `scripts/status_stack.py`, and `scripts/logs_stack.py --tail 200`. If the stack was explicitly stopped/down before reboot, start it with `scripts/start_stack.py`. |
| Worker logs needed | `docker ps --filter label=asr.managed=true --filter label=asr.stack=stt-server`, then `docker logs --tail 200 <container>`; workers publish no host ports and use `asr_internal`. |
| `smoke_models.py` reports `[FAIL]` or no compatible fixture | Confirm the model is enabled and its declared `languages` match bundled fixtures (`en`, `fr`, `ar`/`ary`), pass `--fixture MODEL=[LANG:]PATH` for other languages/dialects, and check gateway/worker logs. Verify `--base-url`, API key, and timeout; the script exits non-zero on any failure and redacts keys. |
| `load_test.py` threshold failure or job timeout | Inspect the reported error details and queue/processing/latency percentiles, adjust concurrency or request/job timeouts only after checking GPU/worker capacity, and choose release thresholds via `--max-error-rate`, `--max-p50-ms`/`--max-p95-ms`/`--max-p99-ms`, and `--min-throughput`. Cancelled subset jobs are reported separately from errors. |

### 8. Release checks

The default test suite (`uv run pytest`, `uv run mypy`, `uv run ruff check .`)
runs script syntax/unit checks and dry-run/preflight/stack tests with fake
probes and fake runners; it requires no Docker daemon, GPU, or network.

A real release additionally requires the following documented release checks
on the respective machines:

1. **Connected Linux build host:** run
   `python3 scripts/build_offline_bundle.py --output dist/asr-offline-bundle
   --archive dist/asr-offline-bundle.tar.gz`, confirm all five images build,
   `scripts/verify_bundle.py --bundle-dir dist/asr-offline-bundle --archive
   dist/asr-offline-bundle.tar.gz` passes, and confirm the archive contains no
   weights/secrets/state.
2. **Air-gapped Ubuntu target with NVIDIA container runtime and real GPUs:**
   extract the archive, place approved snapshots under `/models`, prepare
   configs/secrets/state, and run `scripts/preflight.py`,
   `scripts/load_images.py`, `scripts/start_stack.py`,
   `scripts/status_stack.py`, and `scripts/verify_docker_stack.py` (plus the
   applicable `scripts/check_worker_*.py` real-GPU acceptance checks) with the
   NVIDIA runtime available. Confirm the gateway and supervisor recover after a
   host reboot and that `/readyz` is HTTP 200 without internet access.
   Run the target-host GPU smoke and load release checks with real weights:
   `scripts/smoke_models.py --base-url http://127.0.0.1:8080` (every enabled
   model passes transcript, language, segment, SRT/VTT, and timing checks; use
   `--fixture` for dialect-specific audio) and
   `scripts/load_test.py --base-url http://127.0.0.1:8080 --concurrency 4
   --duration 120 --max-p95-ms 5000` (thresholds chosen for the release/pilot).
   Confirm the reported queue/processing/latency percentiles and throughput meet
   the release target before external apps depend on the stack. The default
   unit tests use fake HTTP transports and do not require a GPU, weights, or
   network; real smoke/load execution remains a target-host release check.
