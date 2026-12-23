# ADR 0005: Offline image-tarball delivery with CUDA 13 baseline and external weights

- Status: Accepted
- Date: 2026-12-21

## Context

The target Ubuntu host with 2×H200 GPUs has no internet access at runtime. It already has Docker, the NVIDIA driver, and the NVIDIA Container Toolkit. The repository must carry everything needed to build, transfer, validate, and run the solution, while model weights (tens of gigabytes) are supplied separately by host path. Driver capability determines which CUDA/vLLM/PyTorch pins work.

## Decision

Pin the build baseline to NVIDIA driver R580+ (CUDA 13.x): vLLM v0.35.0 CUDA 13.2 image for `worker-vllm`, CUDA 13.x PyTorch in `worker-qwen-hf` and `worker-transformers5`, Python 3.12 in Python-built images, and CUDA 13.2-compatible runtime constraints. On a connected machine, build the five images (gateway, supervisor, and three worker runtime images) and export them with `docker save` (compressed) into an offline bundle alongside Compose configuration, example manifests/keys, scripts, and docs. The bundle never contains weights. Target scripts validate prerequisites (OS, driver >= R580, Docker, Compose, NVIDIA runtime, GPU count/visibility, disk, ports, manifest validity, and model paths), load images, start gateway/supervisor, and run GPU smoke/load checks. If the target driver is older than R580, image pins must be adjusted on the connected build host before bundling.

## Consequences

- The offline host needs no registry, package index, or network access; only model snapshot directories must be copied separately.
- The bundle is large because it contains three CUDA worker images plus the small gateway and supervisor images; this is accepted as the cost of self-contained offline delivery.
- Older drivers are not supported by default; preflight fails clearly with the required baseline.
- There is no GGUF/CPU fallback in v1; GPU BF16 snapshots are the supported model format.
