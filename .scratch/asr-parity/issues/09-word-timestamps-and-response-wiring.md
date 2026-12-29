# 09: Word timestamp support and response wiring

**What to build:** Callers can request word-level timestamp granularity and receive words in verbose_json when supported by the model/worker, with truthful metadata when only segment granularity is available. Native worker word timestamps are preferred, subtitle output remains correct, and capability discovery/model validation reflects word-timestamp support.

**Blocked by:** 01 Capability contract and discovery endpoints, 04 Rich OpenAI-compatible batch contract

**Status:** ready-for-agent

- [ ] Word timestamp capability is declared/reported and validated before cold start; models without it follow the documented segment-fallback behavior rather than failing unless the request contract requires words.
- [ ] Verbose_json includes optional word entries with start/end/text (and available metadata) when word timestamps are available; segment fields remain standard and intact.
- [ ] SRT/VTT rendering works from segments and words consistently; sync and durable jobs return the same structures.
- [ ] Deterministic fake worker can emit native word timestamps; tests cover word requests, fallback metadata, invalid granularity, jobs parity, and capability discovery.
