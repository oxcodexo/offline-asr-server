"""Integration tests for two-class scheduling, timeouts, and bounded queues."""

from __future__ import annotations

import concurrent.futures
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx
from fastapi import FastAPI

from asr_gateway import create_app
from tests.supervisor_support import serve_app
from tests.support import (
    API_KEY,
    GatewayFiles,
    RegionListDetector,
    WholeAudioSpeechDetector,
    assert_no_files,
    control_fake_worker,
    fake_worker_state,
    generate_audio,
    release_fake_worker,
    write_gateway_files,
)

AUTH_HEADERS = {"Authorization": f"Bearer {API_KEY}"}


def _write_files(root: Path, worker_url: str, **kwargs: Any) -> GatewayFiles:
    return write_gateway_files(
        root,
        worker_url=worker_url,
        api_keys=[
            {
                "label": "tests",
                "key": API_KEY,
                "rate_limit_per_minute": 100_000,
            }
        ],
        **kwargs,
    )


def _make_app(files: GatewayFiles, *, detector: Any | None = None) -> FastAPI:
    return create_app(
        files.config,
        files.secrets,
        vad_detector=detector if detector is not None else WholeAudioSpeechDetector(),
    )


def wait_until(
    predicate: Callable[[], bool],
    *,
    timeout: float = 5.0,
    interval: float = 0.01,
    message: str = "condition not met",
) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError(message)


def scheduler_snapshot(app: FastAPI, model_id: str = "fake-echo") -> dict[str, int]:
    deadline = time.monotonic() + 2.0
    while True:
        try:
            return cast(dict[str, int], app.state.schedulers.snapshot()[model_id])
        except RuntimeError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.001)


def post_transcription(
    base_url: str,
    audio: Path,
    *,
    request_id: str,
    timeout: float = 15.0,
) -> httpx.Response:
    return httpx.post(
        f"{base_url}/v1/audio/transcriptions",
        headers={**AUTH_HEADERS, "X-Request-ID": request_id},
        files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
        data={"model": "fake-echo"},
        timeout=timeout,
        trust_env=False,
    )


def submit_job(
    base_url: str,
    audio: Path,
    *,
    timeout: float = 10.0,
) -> httpx.Response:
    return httpx.post(
        f"{base_url}/v1/jobs",
        headers=AUTH_HEADERS,
        files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
        data={"model": "fake-echo"},
        timeout=timeout,
        trust_env=False,
    )


def fetch_job(base_url: str, job_id: str) -> dict[str, Any]:
    response = httpx.get(
        f"{base_url}/v1/jobs/{job_id}",
        headers=AUTH_HEADERS,
        timeout=5.0,
        trust_env=False,
    )
    assert response.status_code == 200, response.text
    return cast(dict[str, Any], response.json())


def cancel_job(base_url: str, job_id: str) -> httpx.Response:
    return httpx.post(
        f"{base_url}/v1/jobs/{job_id}/cancel",
        headers=AUTH_HEADERS,
        timeout=5.0,
        trust_env=False,
    )


def wait_for_job_status(
    base_url: str,
    job_id: str,
    status: str,
    *,
    timeout: float = 5.0,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last: dict[str, Any] = {}
    while time.monotonic() < deadline:
        last = fetch_job(base_url, job_id)
        if last["status"] == status:
            return last
        if last["status"] in {"succeeded", "failed", "cancelled"}:
            raise AssertionError(
                f"job reached {last['status']!r} while waiting for {status!r}: {last}"
            )
        time.sleep(0.01)
    raise AssertionError(f"job did not reach {status!r}; last state: {last}")


def _release_all_and_disable_block(worker_url: str) -> None:
    release_fake_worker(worker_url)
    control_fake_worker(worker_url, block_all=False)
    release_fake_worker(worker_url)


def test_sync_overtakes_queued_async_chunks_with_fifo_and_no_preemption(
    tmp_path: Path, worker_url: str
) -> None:
    files = _write_files(
        tmp_path,
        worker_url,
        worker_concurrency=1,
        chunk_max_seconds=1.0,
    )
    detector = RegionListDetector([(0.0, 1.0), (1.5, 2.5)])
    audio = generate_audio(tmp_path / "clip.wav", seconds=3.0)
    app = _make_app(files, detector=detector)
    control_fake_worker(worker_url, block_all=True)

    try:
        with (
            serve_app(app) as base_url,
            concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool,
        ):
            try:
                submitted = submit_job(base_url, audio)
                assert submitted.status_code == 202, submitted.text
                job_id = submitted.json()["id"]

                wait_until(
                    lambda: (
                        fake_worker_state(worker_url)["in_flight"] == 1
                        and len(fake_worker_state(worker_url)["request_order"]) == 1
                    ),
                    message="first async chunk did not start",
                )
                order = fake_worker_state(worker_url)["request_order"]
                assert order[0]["chunk_ids"] == ["chunk-000"]
                assert order[0]["request_id"].startswith(job_id)
                snapshot = scheduler_snapshot(app)
                assert snapshot["in_flight"] == 1
                assert snapshot["active_async_jobs"] == 1
                assert snapshot["queued_async_jobs"] == 0

                first_sync = pool.submit(
                    post_transcription,
                    base_url,
                    audio,
                    request_id="sync-1",
                )
                wait_until(
                    lambda: scheduler_snapshot(app)["queued_sync"] == 1,
                    message="first sync request did not queue",
                )
                second_sync = pool.submit(
                    post_transcription,
                    base_url,
                    audio,
                    request_id="sync-2",
                )
                wait_until(
                    lambda: scheduler_snapshot(app)["queued_sync"] == 2,
                    message="second sync request did not queue",
                )
                assert len(fake_worker_state(worker_url)["request_order"]) == 1

                # Let the running async chunk finish. The first sync request
                # must dispatch next, and the following chunk must wait.
                release_fake_worker(worker_url, count=1)
                wait_until(
                    lambda: len(fake_worker_state(worker_url)["request_order"]) == 2,
                    message="first sync request was not dispatched",
                )
                order = fake_worker_state(worker_url)["request_order"]
                assert order[1]["request_id"] == "sync-1"
                assert len(order[1]["chunk_ids"]) == 2
                wait_until(
                    lambda: (
                        scheduler_snapshot(app)["queued_sync"] == 1
                        and scheduler_snapshot(app)["queued_async_chunks"] == 1
                    ),
                    message="next async chunk did not queue behind sync",
                )

                release_fake_worker(worker_url, count=1)
                first_response = first_sync.result(timeout=5)
                assert first_response.status_code == 200
                wait_until(
                    lambda: len(fake_worker_state(worker_url)["request_order"]) == 3,
                    message="second sync request was not dispatched",
                )
                order = fake_worker_state(worker_url)["request_order"]
                assert order[2]["request_id"] == "sync-2"
                assert len(order[2]["chunk_ids"]) == 2

                release_fake_worker(worker_url, count=1)
                second_response = second_sync.result(timeout=5)
                assert second_response.status_code == 200
                wait_until(
                    lambda: len(fake_worker_state(worker_url)["request_order"]) == 4,
                    message="queued async chunk was not dispatched",
                )
                order = fake_worker_state(worker_url)["request_order"]
                assert order[3]["request_id"].startswith(job_id)
                assert order[3]["chunk_ids"] == ["chunk-001"]

                release_fake_worker(worker_url, count=1)
                finished = wait_for_job_status(base_url, job_id, "succeeded")
                assert finished["progress"] == {
                    "completed_chunks": 2,
                    "total_chunks": 2,
                }
                wait_until(
                    lambda: fake_worker_state(worker_url)["in_flight"] == 0,
                    message="worker calls did not finish",
                )
                final_order = fake_worker_state(worker_url)["request_order"]
                assert final_order[0]["request_id"].startswith(job_id)
                assert final_order[1]["request_id"] == "sync-1"
                assert final_order[2]["request_id"] == "sync-2"
                assert final_order[3]["chunk_ids"] == ["chunk-001"]
                state = fake_worker_state(worker_url)
                assert state["started_count"] == 4
                assert state["max_in_flight"] == 1
                snapshot = scheduler_snapshot(app)
                assert snapshot["queued_sync"] == 0
                assert snapshot["queued_async_chunks"] == 0
                assert snapshot["in_flight"] == 0
                assert snapshot["dispatched_total"] == 4
            finally:
                _release_all_and_disable_block(worker_url)
    finally:
        _release_all_and_disable_block(worker_url)


def test_worker_concurrency_caps_in_flight_calls_across_jobs_and_sync(
    tmp_path: Path, worker_url: str
) -> None:
    files = _write_files(tmp_path, worker_url, worker_concurrency=2)
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    app = _make_app(files)
    control_fake_worker(worker_url, block_all=True)

    try:
        with (
            serve_app(app) as base_url,
            concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool,
        ):
            try:
                job_ids: list[str] = []
                for _ in range(3):
                    response = submit_job(base_url, audio)
                    assert response.status_code == 202, response.text
                    job_ids.append(response.json()["id"])

                wait_until(
                    lambda: (
                        fake_worker_state(worker_url)["in_flight"] == 2
                        and scheduler_snapshot(app)["active_async_jobs"] == 2
                        and scheduler_snapshot(app)["queued_async_jobs"] == 1
                    ),
                    message="configured concurrency was not reached",
                )
                assert len(fake_worker_state(worker_url)["request_order"]) == 2
                assert fetch_job(base_url, job_ids[2])["status"] == "queued"
                assert fake_worker_state(worker_url)["max_in_flight"] == 2

                sync_future = pool.submit(
                    post_transcription,
                    base_url,
                    audio,
                    request_id="sync-priority",
                )
                wait_until(
                    lambda: scheduler_snapshot(app)["queued_sync"] == 1,
                    message="sync request did not queue",
                )

                release_fake_worker(worker_url, count=1)
                wait_until(
                    lambda: len(fake_worker_state(worker_url)["request_order"]) == 3,
                    message="sync request did not dispatch after slot release",
                )
                order = fake_worker_state(worker_url)["request_order"]
                assert order[2]["request_id"] == "sync-priority"
                wait_until(
                    lambda: fake_worker_state(worker_url)["in_flight"] == 2,
                    message="replacement call did not occupy freed slot",
                )
                assert fake_worker_state(worker_url)["max_in_flight"] == 2

                deadline = time.monotonic() + 10.0
                while time.monotonic() < deadline:
                    state = fake_worker_state(worker_url)
                    if state["blocked_count"] > 0:
                        release_fake_worker(worker_url, count=1)
                    if sync_future.done() and all(
                        fetch_job(base_url, job_id)["status"] == "succeeded"
                        for job_id in job_ids
                    ):
                        break
                    time.sleep(0.01)
                assert sync_future.result(timeout=5).status_code == 200
                for job_id in job_ids:
                    assert fetch_job(base_url, job_id)["status"] == "succeeded"

                wait_until(lambda: fake_worker_state(worker_url)["in_flight"] == 0)
                state = fake_worker_state(worker_url)
                assert state["started_count"] == 4
                assert state["max_in_flight"] == 2
                assert state["request_order"][2]["request_id"] == "sync-priority"
                snapshot = scheduler_snapshot(app)
                assert snapshot["in_flight"] == 0
                assert snapshot["active_async_jobs"] == 0
                assert snapshot["queued_async_jobs"] == 0
            finally:
                _release_all_and_disable_block(worker_url)
    finally:
        _release_all_and_disable_block(worker_url)


def test_sync_wait_timeout_returns_503_cleans_audio_and_prevents_late_dispatch(
    tmp_path: Path, worker_url: str
) -> None:
    files = _write_files(
        tmp_path,
        worker_url,
        worker_concurrency=1,
        sync_max_wait_seconds=0.2,
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    app = _make_app(files)
    control_fake_worker(worker_url, block_all=True)

    try:
        with serve_app(app) as base_url:
            try:
                submitted = submit_job(base_url, audio)
                assert submitted.status_code == 202, submitted.text
                job_id = submitted.json()["id"]
                wait_until(
                    lambda: (
                        fake_worker_state(worker_url)["in_flight"] == 1
                        and len(fake_worker_state(worker_url)["request_order"]) == 1
                    ),
                    message="async chunk did not start",
                )

                started = time.monotonic()
                timed_out = post_transcription(
                    base_url, audio, request_id="sync-timeout"
                )
                elapsed = time.monotonic() - started
                assert timed_out.status_code == 503
                assert elapsed < 2.0
                assert timed_out.headers["retry-after"] == "5"
                error = timed_out.json()["error"]
                assert error["type"] == "server_error"
                assert error["code"] == "sync_wait_timeout"
                assert "fake-echo" in error["message"]
                snapshot = scheduler_snapshot(app)
                assert snapshot["queued_sync"] == 0
                assert snapshot["sync_timeouts_total"] == 1
                assert_no_files(files.state / "requests")

                # The async chunk is still running; releasing it must not cause
                # the timed-out sync request to be dispatched late.
                assert fake_worker_state(worker_url)["in_flight"] == 1
                release_fake_worker(worker_url, count=1)
                assert wait_for_job_status(base_url, job_id, "succeeded")[
                    "progress"
                ] == {"completed_chunks": 1, "total_chunks": 1}
                wait_until(lambda: fake_worker_state(worker_url)["in_flight"] == 0)
                time.sleep(0.05)
                state = fake_worker_state(worker_url)
                assert state["started_count"] == 1
                assert state["request_count"] == 1
                assert len(state["request_order"]) == 1
                assert scheduler_snapshot(app)["in_flight"] == 0
            finally:
                _release_all_and_disable_block(worker_url)
    finally:
        _release_all_and_disable_block(worker_url)


def test_sync_wait_timeout_behind_one_bounded_async_chunk(
    tmp_path: Path, worker_url: str
) -> None:
    files = _write_files(
        tmp_path,
        worker_url,
        worker_concurrency=1,
        sync_max_wait_seconds=0.1,
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    app = _make_app(files)
    control_fake_worker(worker_url, delay_seconds=1.5)

    try:
        with serve_app(app) as base_url:
            submitted = submit_job(base_url, audio)
            assert submitted.status_code == 202, submitted.text
            job_id = submitted.json()["id"]
            wait_until(
                lambda: (
                    fake_worker_state(worker_url)["in_flight"] == 1
                    and len(fake_worker_state(worker_url)["request_order"]) == 1
                ),
                message="bounded async chunk did not start",
            )

            started = time.monotonic()
            timed_out = post_transcription(
                base_url, audio, request_id="sync-behind-chunk"
            )
            elapsed = time.monotonic() - started
            assert timed_out.status_code == 503
            assert elapsed < 1.0
            assert timed_out.headers["retry-after"] == "5"
            assert timed_out.json()["error"]["code"] == "sync_wait_timeout"
            assert fetch_job(base_url, job_id)["status"] == "running"
            assert_no_files(files.state / "requests")

            finished = wait_for_job_status(base_url, job_id, "succeeded", timeout=6.0)
            assert finished["progress"] == {
                "completed_chunks": 1,
                "total_chunks": 1,
            }
            wait_until(lambda: fake_worker_state(worker_url)["in_flight"] == 0)
            state = fake_worker_state(worker_url)
            assert state["started_count"] == 1
            assert state["request_count"] == 1
            assert len(state["request_order"]) == 1
            snapshot = scheduler_snapshot(app)
            assert snapshot["queued_sync"] == 0
            assert snapshot["sync_timeouts_total"] == 1
            assert snapshot["in_flight"] == 0
    finally:
        control_fake_worker(worker_url, delay_seconds=0.0)


def test_queue_full_rejects_with_503_and_recovers_on_cancel_and_dispatch(
    tmp_path: Path, worker_url: str
) -> None:
    files = _write_files(
        tmp_path,
        worker_url,
        worker_concurrency=1,
        max_queued_jobs_per_model=1,
    )
    audio = generate_audio(tmp_path / "clip.wav", seconds=0.5)
    app = _make_app(files)
    control_fake_worker(worker_url, block_all=True)

    try:
        with serve_app(app) as base_url:
            try:
                first = submit_job(base_url, audio)
                assert first.status_code == 202, first.text
                first_id = first.json()["id"]
                wait_until(
                    lambda: (
                        fetch_job(base_url, first_id)["status"] == "running"
                        and fake_worker_state(worker_url)["in_flight"] == 1
                        and scheduler_snapshot(app)["active_async_jobs"] == 1
                    ),
                    message="first job did not dispatch",
                )
                assert scheduler_snapshot(app)["queued_async_jobs"] == 0

                second = submit_job(base_url, audio)
                assert second.status_code == 202, second.text
                second_id = second.json()["id"]
                assert second.json()["status"] == "queued"
                wait_until(
                    lambda: scheduler_snapshot(app)["queued_async_jobs"] == 1
                )

                rejected = submit_job(base_url, audio)
                assert rejected.status_code == 503
                assert rejected.headers["retry-after"] == "5"
                assert rejected.json()["error"]["code"] == "queue_full"
                assert rejected.json()["error"]["type"] == "server_error"
                snapshot = scheduler_snapshot(app)
                assert snapshot["queued_async_jobs"] == 1
                assert snapshot["queue_rejections_total"] == 1
                assert len(list((files.state / "jobs").iterdir())) == 2

                cancelled = cancel_job(base_url, second_id)
                assert cancelled.status_code == 200
                assert cancelled.json()["status"] == "cancelled"
                wait_until(
                    lambda: scheduler_snapshot(app)["queued_async_jobs"] == 0
                )

                fourth = submit_job(base_url, audio)
                assert fourth.status_code == 202, fourth.text
                fourth_id = fourth.json()["id"]
                wait_until(
                    lambda: scheduler_snapshot(app)["queued_async_jobs"] == 1
                )

                release_fake_worker(worker_url, count=1)
                assert wait_for_job_status(base_url, first_id, "succeeded")[
                    "progress"
                ] == {"completed_chunks": 1, "total_chunks": 1}
                wait_until(
                    lambda: (
                        fake_worker_state(worker_url)["in_flight"] == 1
                        and len(fake_worker_state(worker_url)["request_order"]) == 2
                        and scheduler_snapshot(app)["queued_async_jobs"] == 0
                        and scheduler_snapshot(app)["active_async_jobs"] == 1
                    ),
                    message="queued job did not dispatch after completion",
                )
                order = fake_worker_state(worker_url)["request_order"]
                assert order[1]["request_id"].startswith(fourth_id)

                fifth = submit_job(base_url, audio)
                assert fifth.status_code == 202, fifth.text
                fifth_id = fifth.json()["id"]
                wait_until(
                    lambda: scheduler_snapshot(app)["queued_async_jobs"] == 1
                )

                release_fake_worker(worker_url, count=1)
                assert (
                    wait_for_job_status(base_url, fourth_id, "succeeded")["status"]
                    == "succeeded"
                )
                wait_until(
                    lambda: (
                        fake_worker_state(worker_url)["in_flight"] == 1
                        and len(fake_worker_state(worker_url)["request_order"]) == 3
                    ),
                    message="next queued job did not dispatch",
                )
                order = fake_worker_state(worker_url)["request_order"]
                assert order[2]["request_id"].startswith(fifth_id)

                release_fake_worker(worker_url, count=1)
                assert (
                    wait_for_job_status(base_url, fifth_id, "succeeded")["status"]
                    == "succeeded"
                )
                wait_until(lambda: fake_worker_state(worker_url)["in_flight"] == 0)
                state = fake_worker_state(worker_url)
                assert state["started_count"] == 3
                assert state["max_in_flight"] == 1
                assert not any(
                    entry["request_id"].startswith(second_id)
                    for entry in state["request_order"]
                )
                snapshot = scheduler_snapshot(app)
                assert snapshot["queued_async_jobs"] == 0
                assert snapshot["active_async_jobs"] == 0
                assert snapshot["in_flight"] == 0
            finally:
                _release_all_and_disable_block(worker_url)
    finally:
        _release_all_and_disable_block(worker_url)


def test_cancelling_running_job_prevents_next_chunk_with_blocked_worker(
    tmp_path: Path, worker_url: str
) -> None:
    files = _write_files(
        tmp_path,
        worker_url,
        worker_concurrency=1,
        chunk_max_seconds=1.0,
    )
    detector = RegionListDetector([(0.0, 1.0), (1.5, 2.5)])
    audio = generate_audio(tmp_path / "clip.wav", seconds=3.0)
    app = _make_app(files, detector=detector)
    control_fake_worker(worker_url, block_all=True)

    try:
        with serve_app(app) as base_url:
            try:
                submitted = submit_job(base_url, audio)
                assert submitted.status_code == 202, submitted.text
                job_id = submitted.json()["id"]
                wait_until(
                    lambda: (
                        fetch_job(base_url, job_id)["status"] == "running"
                        and fetch_job(base_url, job_id)["total_chunks"] == 2
                        and fake_worker_state(worker_url)["in_flight"] == 1
                    ),
                    message="job did not start its first chunk",
                )

                cancelled = cancel_job(base_url, job_id)
                assert cancelled.status_code == 200
                assert cancelled.json()["status"] == "running"
                assert cancelled.json()["cancel_requested"] is True

                release_fake_worker(worker_url, count=1)
                finished = wait_for_job_status(base_url, job_id, "cancelled")
                assert finished["progress"] == {
                    "completed_chunks": 1,
                    "total_chunks": 2,
                }
                time.sleep(0.05)
                state = fake_worker_state(worker_url)
                assert state["started_count"] == 1
                assert len(state["request_order"]) == 1
                assert state["request_order"][0]["chunk_ids"] == ["chunk-000"]
                snapshot = scheduler_snapshot(app)
                assert snapshot["in_flight"] == 0
                assert snapshot["active_async_jobs"] == 0
                assert snapshot["queued_async_jobs"] == 0
            finally:
                _release_all_and_disable_block(worker_url)
    finally:
        _release_all_and_disable_block(worker_url)
