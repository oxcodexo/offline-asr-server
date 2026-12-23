# ADR 0002: Runtime-specific worker images and manifest-driven local model paths

- Status: Accepted
- Date: 2026-12-21

## Context

The required models have different runtime requirements and incompatible pins: fihrIA-ASR publishes against `qwen-asr==0.0.6` with `transformers==4.57.6` (its vLLM extra pins vLLM 0.14.0), Voxtral Mini/Small run on vLLM (v0.35.0 current with Mistral tokenizer/config/load flags), and Voxtral Realtime offline batch requires Transformers 5.2+. Runtime internet access is impossible on the target host. Adding models should not require gateway changes.

## Decision

Build five images: gateway (no CUDA model runtime), supervisor (private control plane, no model runtime), and three worker runtime images — `worker-qwen-hf`, `worker-vllm`, and `worker-transformers5`. The supervisor image is required by ADR 0001's two-service Compose topology. Each worker contains thin adapters implementing a uniform internal HTTP contract (`/health`, `/capabilities`, `/transcribe`). Models are declared in one manifest; each entry selects an adapter and an arbitrary host directory containing a complete BF16 Hugging Face snapshot, mounted read-only. All worker environments force offline mode. Adding a new model in an existing runtime family is manifest-only; adding a new runtime family means a new worker image and adapter. GGUF and llama.cpp are not supported in v1.

## Consequences

- Runtime dependency conflicts are isolated; the cost is three large CUDA worker images plus the small gateway and supervisor images in the offline bundle.
- The offline host must provide weights as complete snapshot directories with expected config/tokenizer files (including Voxtral `params.json`/`tekken.json`).
- qwen-asr's higher-throughput vLLM backend is not available in v1 because it pins vLLM 0.14.0; Transformers backend performance will be validated by the GPU smoke/benchmark path, and an extra worker image can be added later if needed.
- Model-specific quirks (fihrIA tokenizer/EOS/output format, Voxtral vLLM flags, Voxtral Realtime Transformers loading) are contained inside adapters.
