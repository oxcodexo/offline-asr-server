# 02: Manifest templates, multi-model routing, capability validation, and key permissions

**What to build:** An operator can declare multiple models in one manifest, including disabled templates for all supported model families, and make a model available by enabling its entry and pointing it at a local snapshot directory and GPU placement. Requests select models by ID or alias and are rejected with deterministic client errors when the API key lacks permission, the language is outside the model's declared list, or an unsupported capability is requested — all before any worker starts.

**Blocked by:** 01

**Status:** resolved

- [x] The manifest supports every model field: `id`, `enabled`, `aliases`, `adapter`, `path`, `gpu_ids`, `gpu_memory_utilization`, `tensor_parallel_size`, `preload`, `idle_ttl_seconds`, `chunk_max_seconds`, `languages`, `capabilities`, `worker concurrency`, and `adapter_options`, plus a global override for intentional GPU oversubscription.
- [x] The example manifest ships disabled templates for `fihria-asr-0.6b`, `fihria-asr-1.7b`, `moulsot-0.3`, `voxtral-mini-3b`, `voxtral-small-24b`, `voxtral-realtime-4b`, and `voxtral-realtime-4b-arabic`, each pre-populated with the correct adapter, declared languages, capabilities, and sensible lifecycle defaults.
- [x] Startup manifest validation fails fast with actionable messages: enabled entries require an existing readable snapshot directory containing the files expected for their adapter (including `params.json`/`tekken.json` where applicable for Voxtral); disabled entries ignore path requirements; IDs and aliases are unique and valid; adapters are known; GPU IDs are valid and non-empty; tensor-parallel size equals the number of listed GPUs; utilization is within range; and the sum of declared utilization across all enabled models on each GPU is at most 1.0 (counted on every GPU of a tensor-parallel model), unless the explicit oversubscription override converts it to a warning.
- [x] Models resolve by public ID or alias. Unknown or disabled models return `404` `model_not_found`; no default model exists. `GET /v1/models` lists only enabled models with ID, aliases, declared languages, and capabilities.
- [x] Language hints are normalized to canonical ISO-style codes; a hint outside a model's non-empty declared language list returns `422`; empty/omitted lists let any hint pass through; a missing hint is allowed. Unsupported requested capabilities (word timestamps, diarization, translation, or non-segment timestamp granularities) are rejected with `422`; `adapter_options` is accepted only as a JSON object and passed through unchanged.
- [x] The API key secret configuration supports a label, key value, optional allowed-model list, and optional per-key rate limit (default 60 requests/minute). A disallowed model returns `403`; exceeding the rate limit returns `429` with `Retry-After`; key values never appear in logs or errors.
- [x] Tests cover valid/invalid manifests, all reservation rules including tensor-parallel and oversubscription, templates remaining disabled, ID/alias routing, `/v1/models` shaping, language/capability rejection, key permissions, and rate limiting with synthetic manifests and fake workers. The manifest validator is reusable by the target preflight script.

## Comments

Implemented in `e041436`, with code-review fixes in `d9d4e0f`. Final verification: 123 tests passed, `mypy` and `ruff check .` clean.
