"""Bounded-label Prometheus metrics for the gateway."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

from asr_contracts.supervisor import WORKER_STATES

DEFAULT_HTTP_BUCKETS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    300.0,
)
DEFAULT_COLD_START_BUCKETS = (
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
    10.0,
    30.0,
    60.0,
    120.0,
    300.0,
)


def _escape_label(value: str) -> str:
    return value.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def _format_labels(labels: tuple[tuple[str, str], ...]) -> str:
    if not labels:
        return ""
    rendered = ",".join(
        f'{name}="{_escape_label(value)}"' for name, value in labels
    )
    return "{" + rendered + "}"


def _format_value(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:.9g}"


class _Counter:
    def __init__(
        self,
        name: str,
        help_text: str,
        labelnames: Sequence[str],
        *,
        lock: threading.RLock,
    ) -> None:
        self.name = name
        self.help = help_text
        self.labelnames = tuple(labelnames)
        self._lock = lock
        self._values: dict[tuple[str, ...], float] = {}

    def _key(self, labels: Mapping[str, str]) -> tuple[str, ...]:
        return tuple(str(labels[name]) for name in self.labelnames)

    def inc(self, labels: Mapping[str, str], amount: float = 1.0) -> None:
        with self._lock:
            key = self._key(labels)
            self._values[key] = self._values.get(key, 0.0) + amount

    def render_lines(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} counter"]
        with self._lock:
            items = sorted(self._values.items())
        for key, value in items:
            labels = tuple(zip(self.labelnames, key, strict=True))
            lines.append(f"{self.name}{_format_labels(labels)} {_format_value(value)}")
        return lines


class _Histogram:
    def __init__(
        self,
        name: str,
        help_text: str,
        labelnames: Sequence[str],
        buckets: Sequence[float],
        *,
        lock: threading.RLock,
    ) -> None:
        self.name = name
        self.help = help_text
        self.labelnames = tuple(labelnames)
        self.buckets = tuple(sorted(float(bucket) for bucket in buckets))
        self._lock = lock
        self._counts: dict[tuple[str, ...], int] = {}
        self._sums: dict[tuple[str, ...], float] = {}
        self._bucket_counts: dict[tuple[str, ...], list[int]] = {}

    def _key(self, labels: Mapping[str, str]) -> tuple[str, ...]:
        return tuple(str(labels[name]) for name in self.labelnames)

    def observe(self, labels: Mapping[str, str], value: float) -> None:
        value = max(0.0, float(value))
        with self._lock:
            key = self._key(labels)
            self._counts[key] = self._counts.get(key, 0) + 1
            self._sums[key] = self._sums.get(key, 0.0) + value
            counts = self._bucket_counts.setdefault(
                key, [0 for _ in self.buckets]
            )
            for index, upper in enumerate(self.buckets):
                if value <= upper:
                    counts[index] += 1

    def render_lines(self) -> list[str]:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        with self._lock:
            keys = sorted(
                set(self._counts) | set(self._sums) | set(self._bucket_counts)
            )
            bucket_snapshot = {
                key: list(counts)
                for key, counts in self._bucket_counts.items()
            }
            count_snapshot = dict(self._counts)
            sum_snapshot = dict(self._sums)
        for key in keys:
            base_labels = tuple(zip(self.labelnames, key, strict=True))
            counts = bucket_snapshot.get(key, [0 for _ in self.buckets])
            for upper, count in zip(self.buckets, counts, strict=True):
                labels = (*base_labels, ("le", _format_value(upper)))
                lines.append(
                    f"{self.name}_bucket{_format_labels(labels)} {count}"
                )
            inf_labels = (*base_labels, ("le", "+Inf"))
            lines.append(
                f"{self.name}_bucket{_format_labels(inf_labels)} "
                f"{count_snapshot.get(key, 0)}"
            )
            lines.append(
                f"{self.name}_sum{_format_labels(base_labels)} "
                f"{_format_value(sum_snapshot.get(key, 0.0))}"
            )
            lines.append(
                f"{self.name}_count{_format_labels(base_labels)} "
                f"{count_snapshot.get(key, 0)}"
            )
        return lines


class Metrics:
    """Thread-safe metrics registry with intentionally bounded labels."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.http_requests_total = _Counter(
            "asr_http_requests_total",
            "Total public HTTP requests by endpoint, model, and status.",
            ("endpoint", "model", "status"),
            lock=self._lock,
        )
        self.http_request_duration_seconds = _Histogram(
            "asr_http_request_duration_seconds",
            "Public HTTP request latency in seconds.",
            ("endpoint", "model", "status"),
            DEFAULT_HTTP_BUCKETS,
            lock=self._lock,
        )
        self.worker_cold_starts_total = _Counter(
            "asr_worker_cold_starts_total",
            "Total worker cold starts initiated by requests.",
            ("model",),
            lock=self._lock,
        )
        self.worker_cold_start_duration_seconds = _Histogram(
            "asr_worker_cold_start_duration_seconds",
            "Worker cold start duration in seconds.",
            ("model",),
            DEFAULT_COLD_START_BUCKETS,
            lock=self._lock,
        )
        self.chunks_processed_total = _Counter(
            "asr_chunks_processed_total",
            "Total audio chunks processed successfully by workers.",
            ("model",),
            lock=self._lock,
        )
        self.chunk_retries_total = _Counter(
            "asr_chunk_retries_total",
            "Total retried async chunk attempts.",
            ("model",),
            lock=self._lock,
        )
        self.chunk_failures_total = _Counter(
            "asr_chunk_failures_total",
            "Total failed async chunk attempts after retries.",
            ("model",),
            lock=self._lock,
        )
        self.worker_call_failures_total = _Counter(
            "asr_worker_call_failures_total",
            "Total failed worker calls.",
            ("model",),
            lock=self._lock,
        )
        self.job_failures_total = _Counter(
            "asr_job_failures_total",
            "Total failed asynchronous jobs.",
            ("model",),
            lock=self._lock,
        )
        self.sync_requests_total = _Counter(
            "asr_sync_requests_total",
            "Total synchronous transcription requests by terminal status.",
            ("model", "status"),
            lock=self._lock,
        )
        self.sync_request_cancellations_total = _Counter(
            "asr_sync_request_cancellations_total",
            "Total synchronous request cancellation outcomes.",
            ("model", "outcome"),
            lock=self._lock,
        )
        self.streaming_sessions_total = _Counter(
            "asr_streaming_sessions_total",
            "Total WebSocket streaming sessions by model and terminal outcome.",
            ("model", "status"),
            lock=self._lock,
        )

    # -- recording helpers -------------------------------------------------

    def observe_http_request(
        self,
        *,
        endpoint: str,
        model: str,
        status: int,
        duration_seconds: float,
    ) -> None:
        labels = {
            "endpoint": endpoint,
            "model": model,
            "status": str(status),
        }
        self.http_requests_total.inc(labels)
        self.http_request_duration_seconds.observe(labels, duration_seconds)

    def record_cold_start(self, model: str, duration_seconds: float) -> None:
        self.worker_cold_starts_total.inc({"model": model})
        self.worker_cold_start_duration_seconds.observe(
            {"model": model}, duration_seconds
        )

    def record_chunks_processed(self, model: str, count: int) -> None:
        if count > 0:
            self.chunks_processed_total.inc({"model": model}, float(count))

    def record_chunk_retry(self, model: str) -> None:
        self.chunk_retries_total.inc({"model": model})

    def record_chunk_failure(self, model: str) -> None:
        self.chunk_failures_total.inc({"model": model})

    def record_worker_call_failure(self, model: str) -> None:
        self.worker_call_failures_total.inc({"model": model})

    def record_job_failure(self, model: str) -> None:
        self.job_failures_total.inc({"model": model})

    def record_sync_request(self, model: str, status: str) -> None:
        self.sync_requests_total.inc({"model": model, "status": status})

    def record_sync_request_cancellation(self, model: str, outcome: str) -> None:
        self.sync_request_cancellations_total.inc(
            {"model": model, "outcome": outcome}
        )

    def record_streaming_session(self, model: str, status: str) -> None:
        self.streaming_sessions_total.inc({"model": model, "status": status})

    # -- rendering ---------------------------------------------------------

    def render(
        self,
        *,
        queues: Mapping[str, Mapping[str, int]] | None = None,
        jobs: Mapping[str, int] | None = None,
        worker_states: Mapping[str, str] | None = None,
    ) -> str:
        lines: list[str] = []
        for family in (
            self.http_requests_total,
            self.http_request_duration_seconds,
            self.worker_cold_starts_total,
            self.worker_cold_start_duration_seconds,
            self.chunks_processed_total,
            self.chunk_retries_total,
            self.chunk_failures_total,
            self.worker_call_failures_total,
            self.job_failures_total,
            self.sync_requests_total,
            self.sync_request_cancellations_total,
            self.streaming_sessions_total,
        ):
            lines.extend(family.render_lines())

        if queues is not None:
            lines.extend(
                [
                    "# HELP asr_queue_depth Queued calls per model and scheduler class.",
                    "# TYPE asr_queue_depth gauge",
                ]
            )
            for model in sorted(queues):
                snapshot = queues[model]
                values = [
                    ("sync", int(snapshot.get("queued_sync", 0))),
                    ("async", int(snapshot.get("queued_async_chunks", 0))),
                    ("async_jobs", int(snapshot.get("queued_async_jobs", 0))),
                ]
                for queue_class, value in values:
                    queue_labels: tuple[tuple[str, str], ...] = (
                        ("model", model),
                        ("class", queue_class),
                    )
                    lines.append(
                        f"asr_queue_depth{_format_labels(queue_labels)} {value}"
                    )
            lines.extend(
                [
                    "# HELP asr_in_flight In-flight calls per model and scheduler class.",
                    "# TYPE asr_in_flight gauge",
                ]
            )
            for model in sorted(queues):
                snapshot = queues[model]
                values = [
                    ("sync", int(snapshot.get("in_flight_sync", 0))),
                    ("async", int(snapshot.get("in_flight_async", 0))),
                ]
                for queue_class, value in values:
                    in_flight_labels: tuple[tuple[str, str], ...] = (
                        ("model", model),
                        ("class", queue_class),
                    )
                    lines.append(
                        f"asr_in_flight{_format_labels(in_flight_labels)} {value}"
                    )
            lines.extend(
                [
                    "# HELP asr_async_jobs Active and queued asynchronous jobs per model.",
                    "# TYPE asr_async_jobs gauge",
                ]
            )
            for model in sorted(queues):
                snapshot = queues[model]
                for state_key, metric_state in (
                    ("queued_async_jobs", "queued"),
                    ("active_async_jobs", "active"),
                ):
                    async_job_labels: tuple[tuple[str, str], ...] = (
                        ("model", model),
                        ("state", metric_state),
                    )
                    lines.append(
                        f"asr_async_jobs{_format_labels(async_job_labels)} "
                        f"{int(snapshot.get(state_key, 0))}"
                    )
            lines.extend(
                [
                    "# HELP asr_scheduler_sync_timeouts_total Synchronous wait timeouts.",
                    "# TYPE asr_scheduler_sync_timeouts_total counter",
                ]
            )
            for model in sorted(queues):
                snapshot = queues[model]
                timeout_labels: tuple[tuple[str, str], ...] = (("model", model),)
                lines.append(
                    f"asr_scheduler_sync_timeouts_total{_format_labels(timeout_labels)} "
                    f"{int(snapshot.get('sync_timeouts_total', 0))}"
                )
            lines.extend(
                [
                    "# HELP asr_scheduler_queue_rejections_total Async queue rejections.",
                    "# TYPE asr_scheduler_queue_rejections_total counter",
                ]
            )
            for model in sorted(queues):
                snapshot = queues[model]
                rejection_labels: tuple[tuple[str, str], ...] = (("model", model),)
                lines.append(
                    f"asr_scheduler_queue_rejections_total{_format_labels(rejection_labels)} "
                    f"{int(snapshot.get('queue_rejections_total', 0))}"
                )

        if jobs is not None:
            lines.extend(
                [
                    "# HELP asr_job_count Asynchronous jobs by current state.",
                    "# TYPE asr_job_count gauge",
                ]
            )
            for state in sorted(jobs):
                job_labels: tuple[tuple[str, str], ...] = (("state", state),)
                lines.append(
                    f"asr_job_count{_format_labels(job_labels)} {int(jobs[state])}"
                )

        if worker_states is not None:
            lines.extend(
                [
                    "# HELP asr_worker_state Current worker state per model (one-hot).",
                    "# TYPE asr_worker_state gauge",
                ]
            )
            all_states = WORKER_STATES
            for model in sorted(worker_states):
                current = worker_states[model]
                for state in all_states:
                    worker_labels: tuple[tuple[str, str], ...] = (
                        ("model", model),
                        ("state", state),
                    )
                    value = 1 if state == current else 0
                    lines.append(
                        f"asr_worker_state{_format_labels(worker_labels)} {value}"
                    )

        return "\n".join(lines) + "\n"


def metric_endpoint_label(route: Any) -> str:
    """Return a bounded endpoint label for a Starlette request scope route."""

    if route is None:
        return "unmatched"
    path = getattr(route, "path", None)
    if isinstance(path, str) and path:
        return path
    return "unmatched"


__all__ = ["Metrics", "metric_endpoint_label"]
