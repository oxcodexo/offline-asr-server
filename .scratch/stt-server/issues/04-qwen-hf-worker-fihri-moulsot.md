# 04: worker-qwen-hf runtime and fihrIA/MoulSot adapter

**What to build:** A pinned GPU worker image serves fihrIA-ASR 0.6B, fihrIA-ASR 1.7B, and MoulSot v0.3 from read-only local Hugging Face snapshot directories over the internal worker contract, using `qwen-asr==0.0.6` and Transformers 4.57.6's Transformers backend with no network access. fihrIA's custom Darija tokenizer, EOS handling, and language-prefix output quirks are handled inside the adapter so clients receive clean normalized transcripts.

**Blocked by:** 03

**Status:** resolved

- [x] A worker image builds with Python 3.12, pinned `qwen-asr==0.0.6`, `transformers==4.57.6`, and compatible CUDA 13.x PyTorch, with no vLLM installed. It contains the worker runtime implementing the health, capabilities, and transcribe endpoints behind the internal token, structured JSON logs, and offline environment settings (`HF_HUB_OFFLINE`, `TRANSFORMERS_OFFLINE`, telemetry disabled). It never attempts runtime downloads.
- [x] At startup the worker validates the mounted model snapshot files required for the selected adapter (config, tokenizer artifacts including custom tokenizer files, BF16 weights), loads the model in BF16 on the assigned GPU, and applies the declared GPU memory reservation via a PyTorch per-process memory fraction. Invalid or unreadable snapshots fail startup clearly and respect the read-only mount.
- [x] The fihrIA adapter transcribes the ordered chunk list with the qwen-asr Transformers backend for both 0.6B and 1.7B snapshots. It uses the snapshot's 89k Darija tokenizer, derives EOS handling from the tokenizer's own end-of-turn token ID rather than hardcoded Qwen2 EOS IDs, avoids the default transcription EOS quirk, supports configurable batch size and max new tokens derived from chunk duration/options, and honors an optional language hint.
- [x] fihrIA output parsing handles language-prefixed responses both with and without the `<asr_text>` marker, maps Darija to the canonical language code, strips prompt/marker tokens, and returns clean chunk text. Text normalization and trimming are deterministic.
- [x] The MoulSot adapter loads the v0.3 snapshot through the same qwen-asr Transformers pipeline and applies equivalent normalized output parsing. Shared parsing, language mapping, and text cleanup logic is reused between fihrIA and MoulSot where applicable.
- [x] Errors are classified and returned in a normalized error shape: deterministic input/inference errors are marked non-retryable, while runtime/cold-start/infrastructure failures are marked retryable. Logs include worker/model/request IDs and never log audio or transcript content by default.
- [x] Default tests mock the qwen-asr runtime boundary and use fixture snapshots/golden outputs to cover parsing with and without `<asr_text>`, tokenizer-driven EOS configuration, language normalization, chunk ordering, batching, memory-fraction calculation, and error classification. No GPU, weights, or network are required. A documented real-GPU acceptance check exercises a local snapshot and sample audio offline.

## Comments

- Implemented in `f3e451f` (worker runtime, adapters, snapshot validation, Dockerfile, tests, docs, acceptance script).
- Code review findings addressed in `ddd48e3` (CUDA OOM classification, request ID logging on auth/validation failures, strict BF16 config declaration, parser boundary fixes, fake-worker `retryable` field, image version assertions, removed gateway language refactor scope creep).
- Verification: `ruff check .` clean; `mypy src tests` clean; `pytest -q` -> 276 passed, 1 pre-existing Starlette/httpx deprecation warning.
- Real-GPU offline acceptance check is documented in `docs/worker-qwen-hf.md` and implemented in `scripts/check_worker_qwen_hf.py`; not executed here because this environment has no GPU or model weights.
