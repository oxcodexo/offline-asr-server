# 10: worker-transformers5 runtime: Voxtral Realtime batch and generic HF adapter

**What to build:** A pinned Transformers 5 worker image serves Voxtral Realtime 4B (2602) and Voxtral Realtime 4B Arabic in offline batch mode from local snapshots using the Transformers classes and processor, and also provides a generic Hugging Face Transformers adapter for compatible local snapshot models. Both implement the common internal worker contract; realtime streaming remains out of scope for this ticket.

**Blocked by:** 05

**Status:** ready-for-agent

- [ ] The worker image uses Python 3.12, an exact pinned Transformers release at or above 5.2, pinned `mistral-common[audio]` as required, and CUDA 13.x PyTorch, with the shared worker runtime (health, capabilities, transcribe, internal token, offline environment variables, structured logs). The installed patch versions are recorded and reproducible. It validates the mounted snapshot at startup and fails clearly on missing files.
- [ ] The Voxtral Realtime adapter loads a local snapshot offline in BF16 using the processor and Realtime conditional-generation model described by the model family, places it on the assigned GPU, and applies the declared GPU memory reservation. It transcribes an ordered chunk list within the chunk cap, normalizes each chunk's text and optional language, preserves order, and classifies deterministic versus retryable failures. It works with both the multilingual 2602 snapshot and the Arabic fine-tune snapshot without any network access.
- [ ] Templates for `voxtral-realtime-4b` and `voxtral-realtime-4b-arabic` are tuned with the correct adapter, declared languages, and capabilities; streaming over a realtime WebSocket is not advertised and remains documented as a later phase.
- [ ] The generic Hugging Face adapter lets an operator add a compatible local snapshot model by manifest alone, using validated adapter options for model/processor settings, dtype, max new tokens, and language behavior. Unknown or unsupported architectures/options fail with actionable errors at validation or startup, remote code is not fetched, and any opt-in for local custom code is explicit and documented.
- [ ] Worker logs include worker/model/request IDs and exclude audio and transcript content by default. Memory-fraction calculation uses the declared reservation.
- [ ] Default tests mock the Transformers processor/model boundary and use fixture metadata to cover snapshot validation, option validation, generic adapter architecture checks, output normalization, chunk ordering, memory fraction, and error classification without GPU, weights, or network. Documented real-GPU acceptance checks verify both Realtime snapshots and one small generic model fully offline.
