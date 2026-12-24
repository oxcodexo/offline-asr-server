"""Concurrent sync/async load check for a running ASR gateway."""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from asr_deploy.acceptance import (
    DEFAULT_BASE_URL,
    ApiClient,
    AudioUpload,
    HttpTransport,
    decode_json_object,
    redact_secret,
    resolve_api_key,
)
from asr_deploy.common import DeploymentError
from asr_deploy.fixtures import (
    AcceptanceError,
    load_fixture_catalog,
    resolve_fixture_selections,
    select_models,
)

DEFAULT_CONCURRENCY = 2
DEFAULT_REQUESTS = 10
DEFAULT_SYNC_PERCENT = 70.0
DEFAULT_CANCEL_PERCENT = 0.0
DEFAULT_TIMEOUT_SECONDS = 120.0
DEFAULT_JOB_TIMEOUT_SECONDS = 600.0
DEFAULT_POLL_INTERVAL_SECONDS = 0.5

LoadMode = Literal["sync", "async"]
OutcomeStatus = Literal["success", "cancelled", "error"]
TERMINAL_JOB_STATUSES = frozenset({"succeeded", "failed", "cancelled"})
KNOWN_JOB_STATUSES = frozenset({"queued", "running", "succeeded", "failed", "cancelled"})
_ERROR_DETAIL_LIMIT = 1000


@dataclass(frozen=True)
class LoadTarget:
    """One model/fixture/language selection used by the load test."""

    model_id: str
    fixture_id: str
    audio: AudioUpload
    language_hint: str | None = None


@dataclass(frozen=True)
class LoadOptions:
    """Validated execution settings and failure thresholds."""

    concurrency: int = DEFAULT_CONCURRENCY
    requests: int | None = DEFAULT_REQUESTS
    duration_seconds: float | None = None
    sync_percent: float = DEFAULT_SYNC_PERCENT
    cancel_percent: float = DEFAULT_CANCEL_PERCENT
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS
    job_timeout_seconds: float = DEFAULT_JOB_TIMEOUT_SECONDS
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    max_error_rate: float = 0.0
    max_p50_ms: float | None = None
    max_p95_ms: float | None = None
    max_p99_ms: float | None = None
    min_throughput: float | None = None


@dataclass(frozen=True)
class OperationOutcome:
    """The measured outcome of one sync request or async job."""

    index: int
    model_id: str
    mode: LoadMode
    status: OutcomeStatus
    planned_cancel: bool = False
    latency_ms: float | None = None
    error: str | None = None
    queue_ms: float | None = None
    processing_ms: float | None = None


@dataclass(frozen=True)
class LoadExecution:
    """All operation outcomes and timing boundaries for one load run."""

    options: LoadOptions
    targets: tuple[LoadTarget, ...]
    outcomes: tuple[OperationOutcome, ...]
    started_at: float
    finished_at: float


@dataclass(frozen=True)
class LatencyStats:
    """Nearest-rank latency percentiles in milliseconds."""

    count: int
    p50_ms: float | None
    p95_ms: float | None
    p99_ms: float | None
    mean_ms: float | None


@dataclass(frozen=True)
class LoadSummary:
    """Aggregated success, throughput, latency, and threshold results."""

    total_operations: int
    sync_operations: int
    async_operations: int
    successes: int
    cancelled: int
    errors: int
    error_rate: float
    elapsed_seconds: float
    throughput_ops_per_sec: float
    throughput_success_per_sec: float
    latency_all: LatencyStats
    sync_latency: LatencyStats
    async_latency: LatencyStats
    job_queue: LatencyStats
    job_processing: LatencyStats
    error_details: tuple[str, ...]
    violations: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def _finite(value: float, *, name: str) -> float:
    if not math.isfinite(value):
        raise AcceptanceError(f"{name} must be a finite number")
    return value


def validate_options(options: LoadOptions) -> None:
    """Validate load-test settings and thresholds before any request."""

    if options.concurrency < 1:
        raise AcceptanceError("concurrency must be at least 1")
    if options.requests is not None and options.requests < 1:
        raise AcceptanceError("requests must be at least 1")
    if options.requests is not None and options.duration_seconds is not None:
        raise AcceptanceError("specify either requests or duration, not both")
    if options.requests is None and options.duration_seconds is None:
        raise AcceptanceError("either requests or duration must be configured")
    duration: float | None = (
        None
        if options.duration_seconds is None
        else _finite(options.duration_seconds, name="duration")
    )
    if duration is not None and duration <= 0:
        raise AcceptanceError("duration must be greater than 0")
    sync_percent = _finite(options.sync_percent, name="sync percent")
    if sync_percent < 0 or sync_percent > 100:
        raise AcceptanceError("sync percent must be between 0 and 100")
    cancel_percent = _finite(options.cancel_percent, name="cancel percent")
    if cancel_percent < 0 or cancel_percent > 100:
        raise AcceptanceError("cancel percent must be between 0 and 100")
    for timeout_value, timeout_name in (
        (options.timeout_seconds, "timeout"),
        (options.job_timeout_seconds, "job timeout"),
        (options.poll_interval_seconds, "poll interval"),
    ):
        timeout_number = _finite(timeout_value, name=timeout_name)
        if timeout_number <= 0:
            raise AcceptanceError(f"{timeout_name} must be greater than 0")
    max_error_rate = _finite(options.max_error_rate, name="max error rate")
    if max_error_rate < 0 or max_error_rate > 1:
        raise AcceptanceError("max error rate must be between 0 and 1")
    for threshold_value, threshold_name in (
        (options.max_p50_ms, "max p50"),
        (options.max_p95_ms, "max p95"),
        (options.max_p99_ms, "max p99"),
        (options.min_throughput, "min throughput"),
    ):
        if threshold_value is None:
            continue
        threshold_number = _finite(threshold_value, name=threshold_name)
        if threshold_number < 0:
            raise AcceptanceError(f"{threshold_name} must be non-negative")


def is_sync_operation(index: int, sync_percent: float) -> bool:
    """Deterministically interleave sync/async operations at a target ratio."""

    return ((index * sync_percent) % 100.0) < sync_percent


def should_cancel_job(async_index: int, cancel_percent: float) -> bool:
    """Deterministically choose a configurable subset of async jobs to cancel."""

    return ((async_index * cancel_percent) % 100.0) < cancel_percent


def percentile(values: Sequence[float], percent: float) -> float | None:
    """Return a nearest-rank percentile (0-100) or ``None`` for no values."""

    if not values:
        return None
    if not math.isfinite(percent) or percent < 0 or percent > 100:
        raise AcceptanceError("percentile must be between 0 and 100")
    ordered = sorted(values)
    if percent <= 0:
        return ordered[0]
    if percent >= 100:
        return ordered[-1]
    rank = math.ceil((percent / 100.0) * len(ordered))
    index = min(len(ordered) - 1, max(0, rank - 1))
    return ordered[index]


def summarize_latencies(values: Sequence[float]) -> LatencyStats:
    """Compute nearest-rank p50/p95/p99 and mean latency statistics."""

    if not values:
        return LatencyStats(
            count=0, p50_ms=None, p95_ms=None, p99_ms=None, mean_ms=None
        )
    return LatencyStats(
        count=len(values),
        p50_ms=percentile(values, 50),
        p95_ms=percentile(values, 95),
        p99_ms=percentile(values, 99),
        mean_ms=sum(values) / len(values),
    )


def _require_job_object(
    payload: object, *, context: str, expected_id: str | None = None
) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise AcceptanceError(f"{context} returned a non-object job response")
    job_id = payload.get("id")
    if not isinstance(job_id, str) or not job_id.strip():
        raise AcceptanceError(f"{context} response is missing a job id")
    if expected_id is not None and job_id != expected_id:
        raise AcceptanceError(
            f"{context} returned job id {job_id!r}, expected {expected_id!r}"
        )
    status = payload.get("status")
    if not isinstance(status, str) or status not in KNOWN_JOB_STATUSES:
        raise AcceptanceError(
            f"{context} returned invalid job status {status!r}"
        )
    return payload


def _job_status(payload: Mapping[str, Any], *, context: str) -> str:
    status = payload.get("status")
    if not isinstance(status, str) or status not in KNOWN_JOB_STATUSES:
        raise AcceptanceError(f"{context} returned invalid job status {status!r}")
    return status


def _number_or_none(payload: Mapping[str, Any], field: str, *, context: str) -> float | None:
    value = payload.get(field)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise AcceptanceError(f"{context}.{field} must be a finite number or null")
    number = float(value)
    if not math.isfinite(number):
        raise AcceptanceError(f"{context}.{field} must be a finite number or null")
    return number


def _job_timings_ms(
    payload: Mapping[str, Any], *, context: str
) -> tuple[float | None, float | None]:
    created_at = _number_or_none(payload, "created_at", context=context)
    started_at = _number_or_none(payload, "started_at", context=context)
    finished_at = _number_or_none(payload, "finished_at", context=context)
    queue_ms = (
        max(0.0, (started_at - created_at) * 1000.0)
        if created_at is not None and started_at is not None
        else None
    )
    processing_ms = (
        max(0.0, (finished_at - started_at) * 1000.0)
        if started_at is not None and finished_at is not None
        else None
    )
    return queue_ms, processing_ms


def _job_failure_message(payload: Mapping[str, Any], job_id: str) -> str:
    error = payload.get("error")
    if isinstance(error, dict):
        code = error.get("code")
        message = error.get("message")
        parts: list[str] = []
        if isinstance(code, str) and code:
            parts.append(code)
        if isinstance(message, str) and message:
            parts.append(message)
        if parts:
            return f"job {job_id} failed: " + ": ".join(parts)
    if isinstance(error, str) and error.strip():
        return f"job {job_id} failed: {error.strip()}"
    return f"job {job_id} failed"


def _util_job_result_text(payload: Mapping[str, Any], *, job_id: str) -> str:
    result = payload.get("result")
    if not isinstance(result, dict):
        raise AcceptanceError(f"job {job_id} succeeded without a result object")
    text = result.get("text")
    if not isinstance(text, str) or not text.strip():
        raise AcceptanceError(f"job {job_id} succeeded with an empty transcript")
    return text


def _execute_sync(
    client: ApiClient,
    target: LoadTarget,
    *,
    options: LoadOptions,
    clock: Callable[[], float],
) -> float:
    started = clock()
    response = client.transcribe_sync(
        target.model_id,
        target.audio,
        response_format="json",
        language=target.language_hint,
        timeout=options.timeout_seconds,
    )
    payload = decode_json_object(
        response, context=f"sync transcription for model {target.model_id}"
    )
    text = payload.get("text")
    if not isinstance(text, str) or not text.strip():
        raise AcceptanceError(
            f"model {target.model_id!r} returned an empty sync transcript"
        )
    return max(0.0, (clock() - started) * 1000.0)


def _execute_async(
    client: ApiClient,
    target: LoadTarget,
    *,
    index: int,
    cancel_planned: bool,
    options: LoadOptions,
    clock: Callable[[], float],
    sleep: Callable[[float], None],
) -> OperationOutcome:
    started = clock()
    submitted_raw = client.submit_job(
        target.model_id,
        target.audio,
        language=target.language_hint,
        timeout=options.timeout_seconds,
    )
    submitted = _require_job_object(
        submitted_raw, context="POST /v1/jobs"
    )
    job_id = str(submitted["id"])
    if cancel_planned:
        cancel_raw = client.cancel_job(
            job_id, timeout=options.timeout_seconds
        )
        current = _require_job_object(
            cancel_raw,
            context=f"POST /v1/jobs/{job_id}/cancel",
            expected_id=job_id,
        )
        context = f"POST /v1/jobs/{job_id}/cancel"
    else:
        current = submitted
        context = "POST /v1/jobs"
    status = _job_status(current, context=context)
    deadline = started + options.job_timeout_seconds
    while status not in TERMINAL_JOB_STATUSES:
        now = clock()
        if now >= deadline:
            raise AcceptanceError(
                f"job {job_id} did not finish within "
                f"{options.job_timeout_seconds:g}s (last status {status!r})"
            )
        sleep(min(options.poll_interval_seconds, deadline - now))
        now = clock()
        if now >= deadline:
            raise AcceptanceError(
                f"job {job_id} did not finish within "
                f"{options.job_timeout_seconds:g}s (last status {status!r})"
            )
        remaining = max(0.001, deadline - now)
        polled_raw = client.get_job(
            job_id, timeout=min(options.timeout_seconds, remaining)
        )
        current = _require_job_object(
            polled_raw,
            context=f"GET /v1/jobs/{job_id}",
            expected_id=job_id,
        )
        context = f"GET /v1/jobs/{job_id}"
        status = _job_status(current, context=context)
    queue_ms, processing_ms = _job_timings_ms(current, context=context)
    if status == "failed":
        return OperationOutcome(
            index=index,
            model_id=target.model_id,
            mode="async",
            status="error",
            planned_cancel=cancel_planned,
            error=_job_failure_message(current, job_id),
            queue_ms=queue_ms,
            processing_ms=processing_ms,
        )
    if status == "cancelled":
        if cancel_planned:
            return OperationOutcome(
                index=index,
                model_id=target.model_id,
                mode="async",
                status="cancelled",
                planned_cancel=True,
                queue_ms=queue_ms,
                processing_ms=processing_ms,
            )
        raise AcceptanceError(f"job {job_id} was cancelled unexpectedly")
    _util_job_result_text(current, job_id=job_id)
    latency_ms = max(0.0, (clock() - started) * 1000.0)
    return OperationOutcome(
        index=index,
        model_id=target.model_id,
        mode="async",
        status="success",
        planned_cancel=cancel_planned,
        latency_ms=latency_ms,
        queue_ms=queue_ms,
        processing_ms=processing_ms,
    )


def execute_operation(
    client: ApiClient,
    target: LoadTarget,
    *,
    index: int,
    mode: LoadMode,
    cancel_planned: bool,
    options: LoadOptions,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> OperationOutcome:
    """Execute one sync request or async job and capture its outcome."""

    try:
        if mode == "sync":
            latency_ms = _execute_sync(
                client, target, options=options, clock=clock
            )
            return OperationOutcome(
                index=index,
                model_id=target.model_id,
                mode="sync",
                status="success",
                latency_ms=latency_ms,
            )
        return _execute_async(
            client,
            target,
            index=index,
            cancel_planned=cancel_planned,
            options=options,
            clock=clock,
            sleep=sleep,
        )
    except DeploymentError as exc:
        message = str(exc)
        if len(message) > _ERROR_DETAIL_LIMIT:
            message = message[:_ERROR_DETAIL_LIMIT] + "..."
        return OperationOutcome(
            index=index,
            model_id=target.model_id,
            mode=mode,
            status="error",
            planned_cancel=cancel_planned,
            error=message or exc.__class__.__name__,
        )


def run_load(
    client: ApiClient,
    targets: Sequence[LoadTarget],
    options: LoadOptions,
    *,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
) -> LoadExecution:
    """Execute the configured sync/async mix with bounded concurrency."""

    validate_options(options)
    if not targets:
        raise AcceptanceError("at least one load-test target is required")
    target_list = tuple(targets)
    started_at = clock()
    deadline = (
        started_at + options.duration_seconds
        if options.duration_seconds is not None
        else None
    )
    request_total = options.requests if options.requests is not None else 0
    lock = threading.Lock()
    outcomes: list[OperationOutcome] = []
    next_index = 0
    async_counter = 0

    def worker() -> None:
        nonlocal next_index, async_counter
        while True:
            with lock:
                if deadline is not None:
                    if clock() >= deadline:
                        break
                elif next_index >= request_total:
                    break
                index = next_index
                next_index += 1
                if is_sync_operation(index, options.sync_percent):
                    mode: LoadMode = "sync"
                    cancel_planned = False
                else:
                    mode = "async"
                    cancel_planned = should_cancel_job(
                        async_counter, options.cancel_percent
                    )
                    async_counter += 1
            target = target_list[index % len(target_list)]
            outcome = execute_operation(
                client,
                target,
                index=index,
                mode=mode,
                cancel_planned=cancel_planned,
                options=options,
                clock=clock,
                sleep=sleep,
            )
            with lock:
                outcomes.append(outcome)

    if options.requests is not None:
        worker_count = max(1, min(options.concurrency, options.requests))
    else:
        worker_count = max(1, options.concurrency)
    with ThreadPoolExecutor(
        max_workers=worker_count, thread_name_prefix="asr-load"
    ) as executor:
        futures = [executor.submit(worker) for _ in range(worker_count)]
        for future in futures:
            future.result()
    finished_at = clock()
    outcomes.sort(key=lambda item: item.index)
    return LoadExecution(
        options=options,
        targets=target_list,
        outcomes=tuple(outcomes),
        started_at=started_at,
        finished_at=finished_at,
    )


def threshold_violations(
    summary: LoadSummary, options: LoadOptions
) -> list[str]:
    """Return all configured threshold failures for a load summary."""

    violations: list[str] = []
    if summary.total_operations == 0:
        violations.append("no load operations completed")
    if summary.error_rate > options.max_error_rate + 1e-12:
        violations.append(
            f"error rate {summary.error_rate:.2%} exceeds max "
            f"{options.max_error_rate:.2%}"
        )
    latency_checks = (
        ("p50 latency", summary.latency_all.p50_ms, options.max_p50_ms),
        ("p95 latency", summary.latency_all.p95_ms, options.max_p95_ms),
        ("p99 latency", summary.latency_all.p99_ms, options.max_p99_ms),
    )
    for label, value, limit in latency_checks:
        if limit is None:
            continue
        if value is None:
            violations.append(f"{label} threshold set but no successful samples")
        elif value > limit:
            violations.append(f"{label} {value:.1f}ms exceeds max {limit:.1f}ms")
    if (
        options.min_throughput is not None
        and summary.throughput_ops_per_sec + 1e-12 < options.min_throughput
    ):
        violations.append(
            f"throughput {summary.throughput_ops_per_sec:.2f} ops/s is below "
            f"minimum {options.min_throughput:.2f} ops/s"
        )
    return violations


def summarize_execution(execution: LoadExecution) -> LoadSummary:
    """Aggregate outcomes and evaluate failure thresholds."""

    outcomes = execution.outcomes
    total = len(outcomes)
    successes = sum(1 for item in outcomes if item.status == "success")
    cancelled = sum(1 for item in outcomes if item.status == "cancelled")
    errors = sum(1 for item in outcomes if item.status == "error")
    sync_ops = sum(1 for item in outcomes if item.mode == "sync")
    async_ops = sum(1 for item in outcomes if item.mode == "async")
    elapsed = max(0.0, execution.finished_at - execution.started_at)
    throughput = total / elapsed if elapsed > 0 else 0.0
    success_throughput = successes / elapsed if elapsed > 0 else 0.0
    success_latencies = [
        item.latency_ms
        for item in outcomes
        if item.status == "success" and item.latency_ms is not None
    ]
    sync_latencies = [
        item.latency_ms
        for item in outcomes
        if item.status == "success"
        and item.mode == "sync"
        and item.latency_ms is not None
    ]
    async_latencies = [
        item.latency_ms
        for item in outcomes
        if item.status == "success"
        and item.mode == "async"
        and item.latency_ms is not None
    ]
    queue_values = [
        item.queue_ms for item in outcomes if item.queue_ms is not None
    ]
    processing_values = [
        item.processing_ms
        for item in outcomes
        if item.processing_ms is not None
    ]
    error_details: list[str] = []
    seen_errors: set[str] = set()
    for item in outcomes:
        if item.status != "error" or not item.error:
            continue
        detail = f"{item.model_id} ({item.mode}): {item.error}"
        if detail not in seen_errors:
            seen_errors.add(detail)
            error_details.append(detail)
    error_rate = errors / total if total > 0 else 0.0
    summary = LoadSummary(
        total_operations=total,
        sync_operations=sync_ops,
        async_operations=async_ops,
        successes=successes,
        cancelled=cancelled,
        errors=errors,
        error_rate=error_rate,
        elapsed_seconds=elapsed,
        throughput_ops_per_sec=throughput,
        throughput_success_per_sec=success_throughput,
        latency_all=summarize_latencies(success_latencies),
        sync_latency=summarize_latencies(sync_latencies),
        async_latency=summarize_latencies(async_latencies),
        job_queue=summarize_latencies(queue_values),
        job_processing=summarize_latencies(processing_values),
        error_details=tuple(error_details),
        violations=(),
    )
    return replace(
        summary, violations=tuple(threshold_violations(summary, execution.options))
    )


def build_parser(default_fixtures_dir: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run concurrent synchronous transcriptions and asynchronous jobs "
            "against the public gateway API (no admin access required), poll "
            "jobs, optionally cancel a deterministic subset, and report "
            "success/error counts, throughput, latency percentiles, and job "
            "queue/processing times. Exits non-zero when configured failure "
            "thresholds are exceeded."
        )
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"gateway API base URL (default: {DEFAULT_BASE_URL})",
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help="API key (or set ASR_API_KEY); never printed in output or errors",
    )
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="MODEL",
        help="limit to model ID/alias (repeatable; default: all enabled models)",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=default_fixtures_dir,
        help=f"bundled fixture directory (default: {default_fixtures_dir})",
    )
    parser.add_argument(
        "--fixture",
        action="append",
        default=[],
        metavar="MODEL=[LANG:]PATH",
        help="per-model fixture override (repeatable)",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"concurrent workers (default: {DEFAULT_CONCURRENCY})",
    )
    limit_group = parser.add_mutually_exclusive_group()
    limit_group.add_argument(
        "--requests",
        type=int,
        default=None,
        help=f"total operations to run (default if no --duration: {DEFAULT_REQUESTS})",
    )
    limit_group.add_argument(
        "--duration",
        type=float,
        default=None,
        help="run for this many seconds instead of a fixed request count",
    )
    parser.add_argument(
        "--sync-percent",
        type=float,
        default=DEFAULT_SYNC_PERCENT,
        help=(
            "percentage of operations that are synchronous requests; the rest "
            f"are async jobs (default: {DEFAULT_SYNC_PERCENT:g})"
        ),
    )
    parser.add_argument(
        "--cancel-percent",
        type=float,
        default=DEFAULT_CANCEL_PERCENT,
        help=(
            "percentage of async jobs to submit and then cancel "
            f"(default: {DEFAULT_CANCEL_PERCENT:g})"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"per-request HTTP timeout seconds (default: {DEFAULT_TIMEOUT_SECONDS:g})",
    )
    parser.add_argument(
        "--job-timeout",
        type=float,
        default=DEFAULT_JOB_TIMEOUT_SECONDS,
        help=(
            "maximum seconds to wait for each async job to finish "
            f"(default: {DEFAULT_JOB_TIMEOUT_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_POLL_INTERVAL_SECONDS,
        help=(
            "seconds between async job status polls "
            f"(default: {DEFAULT_POLL_INTERVAL_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--max-error-rate",
        type=float,
        default=0.0,
        help=(
            "maximum failed operation fraction 0..1; any error fails by "
            "default (0.0)"
        ),
    )
    parser.add_argument(
        "--max-p50-ms",
        type=float,
        default=None,
        help="optional maximum overall p50 latency threshold in ms",
    )
    parser.add_argument(
        "--max-p95-ms",
        type=float,
        default=None,
        help="optional maximum overall p95 latency threshold in ms",
    )
    parser.add_argument(
        "--max-p99-ms",
        type=float,
        default=None,
        help="optional maximum overall p99 latency threshold in ms",
    )
    parser.add_argument(
        "--min-throughput",
        type=float,
        default=None,
        help="optional minimum overall throughput threshold in operations/second",
    )
    return parser


def _validate_cli(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    if args.requests is not None and args.requests < 1:
        parser.error("--requests must be at least 1")
    if args.duration is not None and (
        not math.isfinite(args.duration) or args.duration <= 0
    ):
        parser.error("--duration must be a positive finite number")
    for name in ("sync_percent", "cancel_percent"):
        value = getattr(args, name)
        if not math.isfinite(value) or value < 0 or value > 100:
            flag = "--" + name.replace("_", "-")
            parser.error(f"{flag} must be between 0 and 100")
    for name in ("timeout", "job_timeout", "poll_interval"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            flag = "--" + name.replace("_", "-")
            parser.error(f"{flag} must be a positive finite number")
    if (
        not math.isfinite(args.max_error_rate)
        or args.max_error_rate < 0
        or args.max_error_rate > 1
    ):
        parser.error("--max-error-rate must be between 0 and 1")
    for name in ("max_p50_ms", "max_p95_ms", "max_p99_ms", "min_throughput"):
        value = getattr(args, name)
        if value is None:
            continue
        if not math.isfinite(value) or value < 0:
            flag = "--" + name.replace("_", "-")
            parser.error(f"{flag} must be a non-negative finite number")


def _format_stats(stats: LatencyStats) -> str:
    if (
        stats.count == 0
        or stats.p50_ms is None
        or stats.p95_ms is None
        or stats.p99_ms is None
        or stats.mean_ms is None
    ):
        return "n=0 (no samples)"
    return (
        f"p50={stats.p50_ms:.1f} p95={stats.p95_ms:.1f} "
        f"p99={stats.p99_ms:.1f} mean={stats.mean_ms:.1f} n={stats.count}"
    )


def loadtest_main(
    argv: Sequence[str] | None = None,
    *,
    default_fixtures_dir: Path,
    transport: HttpTransport | None = None,
    printer: Callable[[str], None] = print,
    clock: Callable[[], float] = time.perf_counter,
    sleep: Callable[[float], None] = time.sleep,
    environ: Mapping[str, str] | None = None,
) -> int:
    parser = build_parser(default_fixtures_dir)
    args = parser.parse_args(argv)
    _validate_cli(parser, args)
    requests = args.requests
    if requests is None and args.duration is None:
        requests = DEFAULT_REQUESTS
    options = LoadOptions(
        concurrency=args.concurrency,
        requests=requests,
        duration_seconds=args.duration,
        sync_percent=args.sync_percent,
        cancel_percent=args.cancel_percent,
        timeout_seconds=args.timeout,
        job_timeout_seconds=args.job_timeout,
        poll_interval_seconds=args.poll_interval,
        max_error_rate=args.max_error_rate,
        max_p50_ms=args.max_p50_ms,
        max_p95_ms=args.max_p95_ms,
        max_p99_ms=args.max_p99_ms,
        min_throughput=args.min_throughput,
    )
    api_key: str | None = None

    def emit(line: str) -> None:
        printer(redact_secret(line, api_key))

    try:
        validate_options(options)
        api_key = resolve_api_key(args.api_key, env=environ)
        client = ApiClient(
            args.base_url,
            api_key,
            timeout=options.timeout_seconds,
            transport=transport,
        )
        fixtures = load_fixture_catalog(args.fixtures_dir)
        models = client.list_models()
        selected_models = select_models(models, args.model)
        selections = resolve_fixture_selections(
            selected_models, fixtures, args.fixture
        )
        uploads: dict[Path, AudioUpload] = {}
        targets: list[LoadTarget] = []
        for selection in selections:
            path = selection.fixture.path
            audio = uploads.get(path)
            if audio is None:
                audio = AudioUpload.from_path(path)
                uploads[path] = audio
            targets.append(
                LoadTarget(
                    model_id=selection.model.id,
                    fixture_id=selection.fixture.id,
                    audio=audio,
                    language_hint=selection.language_hint,
                )
            )
    except DeploymentError as exc:
        print(
            f"error: {redact_secret(str(exc), api_key)}",
            file=sys.stderr,
        )
        return 1

    emit(
        f"Load test targets={len(targets)} concurrency={options.concurrency} "
        + (
            f"requests={options.requests}"
            if options.requests is not None
            else f"duration={options.duration_seconds:g}s"
        )
        + f" sync={options.sync_percent:g}% async={100.0 - options.sync_percent:g}% "
        + f"cancel={options.cancel_percent:g}% of async jobs"
    )
    try:
        execution = run_load(
            client,
            targets,
            options,
            clock=clock,
            sleep=sleep,
        )
    except DeploymentError as exc:
        print(
            f"error: {redact_secret(str(exc), api_key)}",
            file=sys.stderr,
        )
        return 1
    summary = summarize_execution(execution)
    emit(
        f"Load results: success={summary.successes} "
        f"cancelled={summary.cancelled} errors={summary.errors} "
        f"error_rate={summary.error_rate:.2%}"
    )
    emit(
        f"Throughput: elapsed={summary.elapsed_seconds:.2f}s "
        f"ops={summary.throughput_ops_per_sec:.2f}/s "
        f"success={summary.throughput_success_per_sec:.2f}/s"
    )
    emit(f"Latency ms (all): {_format_stats(summary.latency_all)}")
    emit(f"Latency ms (sync): {_format_stats(summary.sync_latency)}")
    emit(f"Latency ms (async): {_format_stats(summary.async_latency)}")
    emit(f"Job queue ms: {_format_stats(summary.job_queue)}")
    emit(f"Job processing ms: {_format_stats(summary.job_processing)}")
    if summary.error_details:
        emit("Errors:")
        for detail in summary.error_details[:5]:
            emit(f"  - {detail}")
        if len(summary.error_details) > 5:
            emit(
                f"  ... {len(summary.error_details) - 5} more distinct error(s)"
            )
    if summary.ok:
        emit("PASS: load test thresholds satisfied")
    else:
        emit("FAIL: threshold violations")
        for violation in summary.violations:
            emit(f"  - {violation}")
    return 0 if summary.ok else 1


__all__ = [
    "DEFAULT_CANCEL_PERCENT",
    "DEFAULT_CONCURRENCY",
    "DEFAULT_JOB_TIMEOUT_SECONDS",
    "DEFAULT_POLL_INTERVAL_SECONDS",
    "DEFAULT_REQUESTS",
    "DEFAULT_SYNC_PERCENT",
    "DEFAULT_TIMEOUT_SECONDS",
    "KNOWN_JOB_STATUSES",
    "TERMINAL_JOB_STATUSES",
    "LatencyStats",
    "LoadExecution",
    "LoadMode",
    "LoadOptions",
    "LoadSummary",
    "LoadTarget",
    "OperationOutcome",
    "OutcomeStatus",
    "build_parser",
    "execute_operation",
    "is_sync_operation",
    "loadtest_main",
    "percentile",
    "run_load",
    "should_cancel_job",
    "summarize_execution",
    "summarize_latencies",
    "threshold_violations",
    "validate_options",
]
