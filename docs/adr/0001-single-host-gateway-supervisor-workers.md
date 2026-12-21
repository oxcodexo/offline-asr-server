# ADR 0001: Single-host Compose with gateway, supervisor, and dynamic per-model workers

- Status: Accepted
- Date: 2026-12-21

## Context

The target is one air-gapped Ubuntu machine with two H200 GPUs. Model families need different runtimes (qwen-asr/Transformers 4, vLLM, Transformers 5) with incompatible dependency pins. Models must be started lazily or preloaded, unloaded when idle, and assigned to specific GPUs without giving the public API process control of the Docker daemon. Kubernetes and external orchestrators add offline operational weight without benefit on a single host.

## Decision

Deploy with Docker Compose using two long-running services: a public **gateway** and a private **supervisor**. The supervisor is the only container with Docker socket access and dynamically creates/starts/stops one worker container per configured model from pre-loaded runtime images, using managed-container labels and an image allowlist. Workers live on a private network, require an internal token, and are never published on host ports. The gateway exposes the public API and a localhost-bound ops port. Model lifecycle includes preload, lazy start, idle unload, health checks, startup timeouts, and orphan reconciliation.

## Consequences

- The public gateway cannot directly control Docker or host processes.
- Workers are isolated by model and runtime, so dependency conflicts and crashes do not cross model boundaries.
- Compose defines only gateway and supervisor statically; worker containers are runtime-managed and must be reconcilable after restarts.
- Single-host only; horizontal scaling and Kubernetes are out of scope.
