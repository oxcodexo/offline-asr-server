# 12: GPU smoke test and load/concurrency scripts

**What to build:** On the target host with real model weights, an operator can run a smoke script that exercises every enabled model end to end through the public API with short speech fixtures and verifies transcripts, languages, timestamped segments, subtitle formats, and timings. A separate load script mixes concurrent synchronous requests and asynchronous jobs and reports latency percentiles, throughput, and failures so the deployment can be benchmarked and validated before external apps depend on it.

**Blocked by:** 11

**Status:** ready-for-agent

- [ ] The repository/bundle includes small, license-clear speech fixtures with provenance notes covering the languages of the supported model families (for example Arabic/Darija and English/French), and allows a per-model fixture override. The smoke script selects a fixture compatible with each model's declared languages.
- [ ] The smoke script accepts API base URL, API key, optional model filter, and fixture overrides; discovers enabled models (or uses the manifest); and for each model submits a sync request with a compatible fixture. It validates a non-empty transcript, returned language, `verbose_json` segment structure with monotonic timestamps within the reported duration, non-empty text, and valid `srt` and `vtt` formatting, and reports per-model pass/fail with timings. It exits non-zero on any failure and never prints the API key.
- [ ] The load script accepts API base URL/key, model selection, concurrency/request count or duration, and a mix of sync requests and async jobs. It polls submitted jobs to completion, optionally cancels a configurable subset, and reports success/error counts, latency percentiles (p50/p95/p99), job queue/processing times, and throughput. It exits non-zero when configured failure thresholds are exceeded, has conservative safe defaults, and does not require admin access.
- [ ] Both scripts support `--help`, strict error handling, timeouts, and offline execution, and their non-network logic is testable without GPU or weights. Default tests run script syntax/lint checks and unit tests where practical; real execution is documented as a target-host release check and referenced by the runbook.
