"""WebSocket streaming transcription tests against the real gateway app."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from asr_gateway import create_app
from asr_gateway.postprocess import ProcessingResult, process_final_text
from asr_gateway.streaming import SessionEmitter, SlowConsumerError
from tests.supervisor_support import wait_until
from tests.support import (
    ADMIN_HEADERS,
    ADMIN_KEY,
    API_HEADERS,
    API_KEY,
    GatewayFiles,
    WholeAudioSpeechDetector,
    block_fake_worker,
    control_fake_worker,
    fake_worker_state,
    generate_audio,
    release_fake_worker,
    write_gateway_files,
)

FRAME_SAMPLES = 512
SAMPLE_RATE = 16_000


class FrameRegionVadSession:
    def __init__(self, regions: list[tuple[float, float]], frame_samples: int) -> None:
        self._regions = regions
        self._frame_samples = frame_samples
        self._sample = 0

    def probability(self, frame: Any) -> float:
        del frame
        start = self._sample / SAMPLE_RATE
        end = (self._sample + self._frame_samples) / SAMPLE_RATE
        self._sample += self._frame_samples
        midpoint = (start + end) / 2
        return 1.0 if any(lo <= midpoint < hi for lo, hi in self._regions) else 0.0

    def reset(self) -> None:
        self._sample = 0


class FrameRegionDetector:
    """Deterministic path and streaming VAD driven by speech time regions."""

    def __init__(self, regions: list[tuple[float, float]]) -> None:
        self._regions = regions

    def detect(self, audio_path: Path) -> list[Any]:
        from asr_gateway.vad import SpeechRegion
        from asr_gateway.wav_io import inspect_wav

        info = inspect_wav(audio_path)
        result: list[SpeechRegion] = []
        for start, end in self._regions:
            start_sample = max(0, min(info.frames, round(start * info.sample_rate)))
            end_sample = max(0, min(info.frames, round(end * info.sample_rate)))
            if end_sample > start_sample:
                result.append(
                    SpeechRegion(start_sample=start_sample, end_sample=end_sample)
                )
        return result

    def open_stream(self) -> FrameRegionVadSession:
        return FrameRegionVadSession(self._regions, FRAME_SAMPLES)


class MutableClock:
    def __init__(self, start: float = 1_700_000_000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now


class UpperPostProcessor:
    name = "test-upper"

    def process(
        self,
        text: str,
        *,
        model_id: str,
        language: str | None = None,
    ) -> ProcessingResult:
        del model_id, language
        return ProcessingResult(
            raw_text=text,
            text=f"{text.upper()}!",
            applied=True,
            stages=("upper", "suffix"),
            processor=self.name,
        )


class ExplodingPostProcessor:
    name = "exploding"

    def process(
        self,
        text: str,
        *,
        model_id: str,
        language: str | None = None,
    ) -> ProcessingResult:
        del text, model_id, language
        raise RuntimeError("processor exploded")


class RewritingRawPostProcessor:
    name = "rewriting-raw"

    def process(
        self,
        text: str,
        *,
        model_id: str,
        language: str | None = None,
    ) -> ProcessingResult:
        del model_id, language
        return ProcessingResult(
            raw_text="rewritten-raw",
            text=f"{text} processed",
            applied=True,
            stages=("rewrite",),
            processor=self.name,
        )


def _pcm_bytes(seconds: float) -> bytes:
    samples = round(seconds * SAMPLE_RATE)
    # Non-zero deterministic PCM; the injected VAD decides speech/silence.
    return b"\x01\x00" * samples


def _make_app(
    files: GatewayFiles,
    *,
    detector: Any | None = None,
    clock: Any | None = None,
    post_processor: Any | None = None,
) -> FastAPI:
    return create_app(
        files.config,
        files.secrets,
        vad_detector=detector or WholeAudioSpeechDetector(),
        clock=clock,
        post_processor=post_processor,
    )


def _receive_until(ws: Any, predicate: Any) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    while True:
        event = ws.receive_json()
        events.append(event)
        if predicate(event):
            return events


def _expect_close(ws: Any) -> WebSocketDisconnect:
    with pytest.raises(WebSocketDisconnect) as exc_info:
        ws.receive_json()
    return exc_info.value


def _assert_ordered(events: list[dict[str, Any]], session_id: str) -> None:
    assert [event["sequence"] for event in events] == list(range(len(events)))
    for sequence, event in enumerate(events):
        assert event["session_id"] == session_id
        assert event["event_id"] == f"{session_id}:{sequence:06d}"


def test_websocket_rejects_invalid_api_key_with_typed_error() -> None:
    pass


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-key"},
        {"Authorization": "Basic dXNlcjpwYXNz"},
    ],
)
def test_websocket_rejects_missing_or_invalid_api_key_with_typed_error(
    tmp_path: Path, worker_url: str, headers: dict[str, str]
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = _make_app(files)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=headers
    ) as ws:
        error_event = ws.receive_json()
        assert error_event["type"] == "error"
        assert error_event["error"]["code"] == "invalid_api_key"
        assert error_event["error"]["status_code"] == 401
        assert error_event["error"]["type"] == "invalid_request_error"
        assert error_event["fatal"] is True
        assert error_event["session_id"]
        closed = _expect_close(ws)
        assert closed.code == 4401
    assert app.state.streaming_sessions.active == 0


def test_websocket_accepts_api_key_query_parameter(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = _make_app(files)
    with TestClient(app) as client, client.websocket_connect(
        f"/v1/audio/stream?model=fake-echo&api_key={API_KEY}"
    ) as ws:
        started = ws.receive_json()
        assert started["type"] == "session.status"
        assert started["status"] == "started"
        ws.send_json({"type": "cancel"})
        events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "cancelled",
        )
        assert events[-1]["status"] == "cancelled"


@pytest.mark.parametrize(
    ("query", "expected_code", "expected_status", "expected_close"),
    [
        ("", "invalid_model", 422, 4400),
        ("model=missing-model", "model_not_found", 404, 4404),
        (
            "model=fake-echo&input_format=bogus",
            "unsupported_input_format",
            422,
            4400,
        ),
        ("model=fake-echo&sample_rate=8000", "invalid_sample_rate", 422, 4400),
        ("model=fake-echo&channels=2", "invalid_channels", 422, 4400),
        ("model=fake-echo&language=!!!", "invalid_language", 422, 4400),
        ("model=fake-echo&language=de", "unsupported_language", 422, 4400),
        ("model=fake-echo&task=translate", "unsupported_capability", 422, 4400),
        ("model=fake-echo&aec=true", "unsupported_capability", 422, 4400),
        ("model=fake-echo&prompt=hello", "unsupported_capability", 422, 4400),
        (
            "model=fake-echo&adapter_options=not-json",
            "invalid_adapter_options",
            422,
            4400,
        ),
    ],
)
def test_websocket_validates_query_inputs_with_typed_errors(
    tmp_path: Path,
    worker_url: str,
    query: str,
    expected_code: str,
    expected_status: int,
    expected_close: int,
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = _make_app(files)
    suffix = f"?{query}" if query else ""
    with TestClient(app) as client, client.websocket_connect(
        f"/v1/audio/stream{suffix}", headers=API_HEADERS
    ) as ws:
        error_event = ws.receive_json()
        assert error_event["type"] == "error"
        assert error_event["error"]["code"] == expected_code
        assert error_event["error"]["status_code"] == expected_status
        assert error_event["fatal"] is True
        closed = _expect_close(ws)
        assert closed.code == expected_close
    assert app.state.streaming_sessions.active == 0


def test_websocket_rejects_model_not_allowed_for_key(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        api_keys=[{"label": "limited", "key": API_KEY, "allowed_models": []}],
    )
    app = _make_app(files)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        error_event = ws.receive_json()
        assert error_event["type"] == "error"
        assert error_event["error"]["code"] == "model_not_allowed"
        assert error_event["error"]["status_code"] == 403
        closed = _expect_close(ws)
        assert closed.code == 4403


def test_raw_pcm_streaming_emits_ordered_events_and_cleans_up(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    detector = FrameRegionDetector([(0.0, 0.6)])
    app = _make_app(files, detector=detector)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo&input_format=pcm_s16le",
        headers=API_HEADERS,
    ) as ws:
        started = ws.receive_json()
        assert started["type"] == "session.status"
        assert started["status"] == "started"
        assert started["model"] == "fake-echo"
        assert started["mode"] == "pseudo_streaming"
        assert started["native_worker_streaming"] is False
        assert started["protocol_version"] == "1"
        assert started["input_format"] == "pcm_s16le"
        assert started["requested_input_format"] == "pcm_s16le"
        assert started["sample_rate"] == SAMPLE_RATE
        assert started["channels"] == 1
        assert "final" in started["events"]
        assert "end" in started["control_messages"]
        assert started["limits"]["max_frame_bytes"] > 0
        assert started["session_id"]
        ws.send_bytes(_pcm_bytes(0.6))
        ws.send_bytes(_pcm_bytes(0.3))
        ws.send_json({"type": "end"})
        events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "completed",
        )
    assert [event["type"] for event in events][-1] == "session.status"
    final_events = [event for event in events if event["type"] == "final"]
    assert len(final_events) == 1
    final = final_events[0]
    assert final["text"].startswith("fake worker transcribed")
    assert final["raw_text"] == final["text"]
    assert final["processing"]["applied"] is False
    assert final["processing"]["processor"] == "identity"
    assert final["processing"]["stages"] == []
    assert final["pseudo"] is True
    assert final["start"] == pytest.approx(0.0)
    assert final["end"] > 0.5
    partials = [event for event in events if event["type"] == "partial"]
    summaries = [event for event in events if event["type"] == "utterance.summary"]
    assert len(partials) == 1
    assert len(summaries) == 1
    assert partials[0]["utterance_id"] == final["utterance_id"]
    assert summaries[0]["utterance_id"] == final["utterance_id"]
    assert summaries[0]["utterances"] == 1
    session_id = started["session_id"]
    _assert_ordered([started, *events], session_id)
    assert events[-1]["utterances"] == 1
    assert events[-1]["utterances_committed"] == 1
    assert events[-1]["duration_seconds"] == pytest.approx(0.9)
    assert not list((files.state / "streaming").glob("**/*"))
    metrics_text = app.state.metrics.render()
    assert (
        'asr_streaming_sessions_total{model="fake-echo",status="started"} 1'
        in metrics_text
    )
    assert (
        'asr_streaming_sessions_total{model="fake-echo",status="completed"} 1'
        in metrics_text
    )


def test_vad_endpointing_commits_multiple_utterances_in_order(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    detector = FrameRegionDetector([(0.0, 0.4), (0.8, 1.2)])
    app = _make_app(files, detector=detector)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        ws.receive_json()
        ws.send_bytes(_pcm_bytes(1.6))
        ws.send_json({"type": "end"})
        events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "completed",
        )
    finals = [event for event in events if event["type"] == "final"]
    partials = [event for event in events if event["type"] == "partial"]
    summaries = [event for event in events if event["type"] == "utterance.summary"]
    assert len(finals) == 2
    assert len(partials) == 2
    assert len(summaries) == 2
    assert finals[0]["utterance_index"] == 1
    assert finals[1]["utterance_index"] == 2
    assert "000001-chunk-000" in finals[0]["text"]
    assert "000002-chunk-000" in finals[1]["text"]
    assert finals[0]["start"] == pytest.approx(0.0)
    assert finals[1]["start"] > finals[0]["end"]
    assert finals[1]["start"] > 0.7
    assert summaries[0]["utterances"] == 1
    assert summaries[1]["utterances"] == 2
    # Partial, final, and summary for each utterance remain adjacent and ordered.
    event_types = [
        event["type"]
        for event in events
        if event["type"] in {"partial", "final", "utterance.summary"}
    ]
    assert event_types == [
        "partial",
        "final",
        "utterance.summary",
        "partial",
        "final",
        "utterance.summary",
    ]
    worker_state = fake_worker_state(worker_url)
    assert worker_state["request_count"] == 2
    assert [
        entry["chunk_ids"] for entry in worker_state["request_order"]
    ] == [["000001-chunk-000"], ["000002-chunk-000"]]


def test_short_speech_blip_is_ignored_by_endpointing(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    detector = FrameRegionDetector([(0.0, 0.12), (0.5, 1.0)])
    app = _make_app(files, detector=detector)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        ws.receive_json()
        ws.send_bytes(_pcm_bytes(1.3))
        ws.send_json({"type": "end"})
        events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "completed",
        )
    finals = [event for event in events if event["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["start"] >= 0.4
    assert "000001-chunk-000" in finals[0]["text"]


def test_max_utterance_seconds_splits_speech_into_multiple_finals(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        streaming={"max_utterance_seconds": 0.5},
    )
    detector = FrameRegionDetector([(0.0, 1.4)])
    app = _make_app(files, detector=detector)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        ws.receive_json()
        ws.send_bytes(_pcm_bytes(1.4))
        ws.send_json({"type": "end"})
        events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "completed",
        )
    finals = [event for event in events if event["type"] == "final"]
    assert len(finals) >= 2
    assert all(final["end"] - final["start"] <= 0.55 for final in finals)
    assert finals[-1]["end"] > 1.0
    for previous, current in zip(finals, finals[1:], strict=False):
        assert current["utterance_index"] == previous["utterance_index"] + 1
        assert current["start"] >= previous["start"]


@pytest.mark.parametrize(
    ("audio_format", "query_format"),
    [("webm", "webm"), ("webm", "auto"), ("opus", "opus")],
)
def test_container_streaming_decodes_webm_and_opus(
    tmp_path: Path, worker_url: str, audio_format: str, query_format: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    audio = generate_audio(
        tmp_path / f"input.{audio_format}", seconds=1.0, audio_format=audio_format
    )
    detector = FrameRegionDetector([(0.0, 0.9)])
    app = _make_app(files, detector=detector)
    with TestClient(app) as client, client.websocket_connect(
        f"/v1/audio/stream?model=fake-echo&input_format={query_format}",
        headers=API_HEADERS,
    ) as ws:
        started = ws.receive_json()
        assert started["type"] == "session.status"
        assert started["requested_input_format"] == query_format
        if query_format != "auto":
            assert started["input_format"] == query_format
        payload = audio.read_bytes()
        for offset in range(0, len(payload), 257):
            ws.send_bytes(payload[offset : offset + 257])
        ws.send_json({"type": "end"})
        events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "completed",
        )
    finals = [event for event in events if event["type"] == "final"]
    assert len(finals) == 1
    assert finals[0]["text"].startswith("fake worker transcribed")
    assert events[-1]["duration_seconds"] == pytest.approx(1.0, abs=0.1)
    assert events[-1]["bytes_received"] == len(audio.read_bytes())


@pytest.mark.parametrize(
    ("input_format", "payload", "expected_code", "expected_status"),
    [
        ("pcm_s16le", b"", "empty_file", 422),
        ("webm", b"", "empty_file", 422),
        ("webm", b"not a webm file", "unsupported_audio_format", 415),
    ],
)
def test_bad_streaming_audio_returns_typed_error(
    tmp_path: Path,
    worker_url: str,
    input_format: str,
    payload: bytes,
    expected_code: str,
    expected_status: int,
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = _make_app(files)
    with TestClient(app) as client, client.websocket_connect(
        f"/v1/audio/stream?model=fake-echo&input_format={input_format}",
        headers=API_HEADERS,
    ) as ws:
        ws.receive_json()
        if payload:
            ws.send_bytes(payload)
        ws.send_json({"type": "end"})
        events = _receive_until(ws, lambda event: event["type"] == "error")
    error_event = events[-1]
    assert error_event["error"]["code"] == expected_code
    assert error_event["error"]["status_code"] == expected_status
    assert error_event["fatal"] is True
    wait_until(lambda: app.state.streaming_sessions.active == 0)
    assert not list((files.state / "streaming").glob("**/*"))


def test_odd_pcm_byte_count_returns_typed_error(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = _make_app(files)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        ws.receive_json()
        ws.send_bytes(b"\x01\x00" * 600 + b"\x01")
        ws.send_json({"type": "end"})
        events = _receive_until(ws, lambda event: event["type"] == "error")
    assert events[-1]["error"]["code"] == "invalid_audio"
    assert events[-1]["error"]["status_code"] == 422


def test_pause_and_resume_control_messages(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    detector = FrameRegionDetector([(0.0, 1.0)])
    app = _make_app(files, detector=detector)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        ws.receive_json()
        ws.send_bytes(_pcm_bytes(0.3))
        ws.send_json({"type": "pause"})
        paused_events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "paused",
        )
        # Audio sent while paused is discarded and does not commit an utterance.
        ws.send_bytes(_pcm_bytes(0.5))
        ws.send_json({"type": "resume"})
        resumed_events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "resumed",
        )
        assert resumed_events[-1]["reason"] == "control"
        ws.send_bytes(_pcm_bytes(0.3))
        ws.send_json({"type": "end"})
        completed_events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "completed",
        )
    events = [*paused_events, *resumed_events, *completed_events]
    finals = [event for event in events if event["type"] == "final"]
    assert len(finals) == 2
    assert finals[0]["utterance_id"] != finals[1]["utterance_id"]
    assert finals[1]["start"] >= finals[0]["end"]
    assert completed_events[-1]["duration_seconds"] == pytest.approx(0.6)


def test_nonfatal_control_errors_keep_session_open(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = _make_app(files)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        ws.receive_json()
        ws.send_text("not json")
        ws.send_json(["not", "an", "object"])
        ws.send_json({"type": ""})
        ws.send_json({"type": "resume"})
        ws.send_json({"type": "unknown"})
        ws.send_bytes(_pcm_bytes(0.3))
        ws.send_json({"type": "end"})
        events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "completed",
        )
    errors = [event for event in events if event["type"] == "error"]
    assert len(errors) == 5
    assert all(error["fatal"] is False for error in errors)
    assert all(error["error"]["code"] == "invalid_control" for error in errors)
    assert any(event["type"] == "final" for event in events)


def test_cancel_control_stops_worker_and_cleans_up_capacity(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    detector = FrameRegionDetector([(0.0, 0.3)])
    app = _make_app(files, detector=detector)
    try:
        block_fake_worker(worker_url, enabled=True)
        with TestClient(app) as client, client.websocket_connect(
            "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
        ) as ws:
            ws.receive_json()
            ws.send_bytes(_pcm_bytes(0.6))
            wait_until(
                lambda: app.state.schedulers.snapshot()["fake-echo"]["in_flight"]
                == 1,
                message="worker call did not start",
            )
            ws.send_json({"type": "cancel"})
            events = _receive_until(
                ws,
                lambda event: event["type"] == "session.status"
                and event["status"] == "cancelled",
            )
            assert not [event for event in events if event["type"] == "final"]
            closed = _expect_close(ws)
            assert closed.code == 1000
        wait_until(
            lambda: app.state.streaming_sessions.active == 0
            and app.state.schedulers.snapshot()["fake-echo"]["in_flight"] == 0,
            message="cancel did not release streaming capacity",
        )
    finally:
        block_fake_worker(worker_url, enabled=False)
        release_fake_worker(worker_url)
        wait_until(
            lambda: fake_worker_state(worker_url)["in_flight"] == 0,
            message="fake worker stayed in flight",
        )
    assert not list((files.state / "streaming").glob("**/*"))


def test_disconnect_releases_worker_capacity_and_cleans_up(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    detector = FrameRegionDetector([(0.0, 0.3)])
    app = _make_app(files, detector=detector)
    try:
        block_fake_worker(worker_url, enabled=True)
        with TestClient(app) as client, client.websocket_connect(
            "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
        ) as ws:
            ws.receive_json()
            ws.send_bytes(_pcm_bytes(0.6))
            wait_until(
                lambda: app.state.schedulers.snapshot()["fake-echo"]["in_flight"]
                == 1,
                message="worker call did not start",
            )
            ws.close()
            wait_until(
                lambda: app.state.streaming_sessions.active == 0
                and app.state.schedulers.snapshot()["fake-echo"]["in_flight"]
                == 0,
                message="disconnect did not release streaming capacity",
            )
    finally:
        block_fake_worker(worker_url, enabled=False)
        release_fake_worker(worker_url)
        wait_until(
            lambda: fake_worker_state(worker_url)["in_flight"] == 0,
            message="fake worker stayed in flight",
        )
    assert not list((files.state / "streaming").glob("**/*"))


def test_worker_failure_emits_typed_fatal_error_and_releases_capacity(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    control_fake_worker(
        worker_url,
        fail_next=1,
        failure_status=500,
        failure_message="stream boom",
    )
    detector = FrameRegionDetector([(0.0, 0.3)])
    app = _make_app(files, detector=detector)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        ws.receive_json()
        ws.send_bytes(_pcm_bytes(0.6))
        events = _receive_until(ws, lambda event: event["type"] == "error")
        error_event = events[-1]
        assert error_event["error"]["code"] == "worker_unavailable"
        assert error_event["error"]["status_code"] == 503
        assert error_event["fatal"] is True
        assert not [event for event in events if event["type"] == "final"]
        closed = _expect_close(ws)
        assert closed.code == 1013
    wait_until(
        lambda: app.state.streaming_sessions.active == 0
        and app.state.schedulers.snapshot()["fake-echo"]["in_flight"] == 0,
        message="worker failure did not release streaming capacity",
    )
    assert not list((files.state / "streaming").glob("**/*"))


def test_stream_worker_queue_timeout_returns_typed_error(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        worker_concurrency=1,
        sync_max_wait_seconds=0.15,
    )
    detector = FrameRegionDetector([(0.0, 0.3)])
    app = _make_app(files, detector=detector)
    try:
        block_fake_worker(worker_url, enabled=True)
        with TestClient(app) as client:
            with client.websocket_connect(
                "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
            ) as first:
                first.receive_json()
                first.send_bytes(_pcm_bytes(0.6))
                wait_until(
                    lambda: app.state.schedulers.snapshot()["fake-echo"][
                        "in_flight"
                    ]
                    == 1,
                    message="first stream worker call did not start",
                )
                with client.websocket_connect(
                    "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
                ) as second:
                    second.receive_json()
                    second.send_bytes(_pcm_bytes(0.6))
                    events = _receive_until(
                        second, lambda event: event["type"] == "error"
                    )
                    error_event = events[-1]
                    assert error_event["error"]["code"] == "stream_worker_timeout"
                    assert error_event["error"]["status_code"] == 503
                    closed = _expect_close(second)
                    assert closed.code == 1013
                first.send_json({"type": "cancel"})
                cancel_events = _receive_until(
                    first,
                    lambda event: event["type"] == "session.status"
                    and event["status"] == "cancelled",
                )
                assert cancel_events[-1]["status"] == "cancelled"
            wait_until(
                lambda: app.state.streaming_sessions.active == 0
                and app.state.schedulers.snapshot()["fake-echo"]["in_flight"]
                == 0,
                message="timeout/cancel did not release streaming capacity",
            )
    finally:
        block_fake_worker(worker_url, enabled=False)
        release_fake_worker(worker_url)
        wait_until(
            lambda: fake_worker_state(worker_url)["in_flight"] == 0,
            message="fake worker stayed in flight",
        )


def test_pending_utterance_backpressure_fails_session_without_leaking_worker(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        worker_concurrency=1,
        streaming={"max_pending_utterances": 1},
    )
    detector = FrameRegionDetector([(0.0, 0.3), (0.6, 0.9), (1.2, 1.5)])
    app = _make_app(files, detector=detector)
    try:
        block_fake_worker(worker_url, enabled=True)
        with TestClient(app) as client, client.websocket_connect(
            "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
        ) as ws:
            ws.receive_json()
            ws.send_bytes(_pcm_bytes(0.6))
            wait_until(
                lambda: app.state.schedulers.snapshot()["fake-echo"]["in_flight"]
                == 1,
                message="first utterance did not reach the worker",
            )
            ws.send_bytes(_pcm_bytes(0.6))
            ws.send_bytes(_pcm_bytes(0.6))
            events = _receive_until(ws, lambda event: event["type"] == "error")
            error_event = events[-1]
            assert error_event["error"]["code"] == "stream_backpressure"
            assert error_event["error"]["status_code"] == 503
            assert error_event["fatal"] is True
            closed = _expect_close(ws)
            assert closed.code == 1013
        wait_until(
            lambda: app.state.streaming_sessions.active == 0
            and app.state.schedulers.snapshot()["fake-echo"]["in_flight"] == 0,
            message="backpressure failure did not release streaming capacity",
        )
    finally:
        block_fake_worker(worker_url, enabled=False)
        release_fake_worker(worker_url)
        wait_until(
            lambda: fake_worker_state(worker_url)["in_flight"] == 0,
            message="fake worker stayed in flight",
        )
    assert not list((files.state / "streaming").glob("**/*"))


def test_slow_consumer_queue_overflow_is_bounded() -> None:
    async def scenario() -> None:
        gate = asyncio.Event()
        blocked = asyncio.Event()

        class BlockingWebSocket:
            async def send_json(self, event: Any) -> None:
                del event
                blocked.set()
                await gate.wait()

        emitter = SessionEmitter(
            websocket=cast(Any, BlockingWebSocket()),
            session_id="slow-session",
            clock=lambda: 1_700_000_000.0,
            queue_size=1,
        )
        emitter.start()
        emitter.emit("session.status", status="started")
        await asyncio.wait_for(blocked.wait(), timeout=1.0)
        emitter.emit("partial", text="first queued while sender is blocked")
        with pytest.raises(SlowConsumerError):
            emitter.emit("partial", text="overflow")
        await emitter.abort()
        gate.set()

    asyncio.run(scenario())


def test_slow_consumer_on_real_endpoint_emits_error_and_releases_capacity(
    tmp_path: Path, worker_url: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        streaming={"outgoing_queue_size": 1},
    )
    blocked = threading.Event()
    gate = threading.Event()

    async def blocking_sender(self: SessionEmitter) -> None:
        while True:
            event = await self._queue.get()
            await self._websocket.send_json(event)
            if isinstance(event, dict) and event.get("type") == "session.status":
                blocked.set()
                while not gate.is_set():
                    await asyncio.sleep(0.01)

    monkeypatch.setattr(SessionEmitter, "_sender_loop", blocking_sender)
    detector = FrameRegionDetector([(0.0, 0.3)])
    app = _make_app(files, detector=detector)
    try:
        with TestClient(app) as client, client.websocket_connect(
            "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
        ) as ws:
            started = ws.receive_json()
            assert started["status"] == "started"
            assert blocked.wait(timeout=2.0)
            ws.send_bytes(_pcm_bytes(0.6))
            error_event = ws.receive_json()
            assert error_event["type"] == "error"
            assert error_event["error"]["code"] == "slow_consumer"
            assert error_event["error"]["status_code"] == 429
            closed = _expect_close(ws)
            assert closed.code == 4408
        wait_until(
            lambda: app.state.streaming_sessions.active == 0
            and app.state.schedulers.snapshot()["fake-echo"]["in_flight"] == 0,
            message="slow consumer did not release streaming capacity",
        )
    finally:
        gate.set()
    assert not list((files.state / "streaming").glob("**/*"))


@pytest.mark.parametrize(
    ("streaming", "action", "expected_code", "expected_status", "expected_close"),
    [
        (
            {"max_frame_bytes": 128},
            "frame",
            "frame_too_large",
            413,
            1009,
        ),
        (
            {"max_message_bytes": 16},
            "message",
            "message_too_large",
            413,
            1009,
        ),
        (
            {"max_buffered_bytes": 1024},
            "buffer",
            "buffered_audio_too_large",
            413,
            1009,
        ),
        (
            {"max_session_duration_seconds": 0.2},
            "duration",
            "session_duration_exceeded",
            422,
            4400,
        ),
    ],
)
def test_streaming_limits_return_typed_errors_and_release_capacity(
    tmp_path: Path,
    worker_url: str,
    streaming: dict[str, Any],
    action: str,
    expected_code: str,
    expected_status: int,
    expected_close: int,
) -> None:
    files = write_gateway_files(
        tmp_path, worker_url=worker_url, streaming=streaming
    )
    app = _make_app(files)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        started = ws.receive_json()
        assert started["type"] == "session.status"
        if action == "frame":
            ws.send_bytes(b"\x00" * 129)
        elif action == "message":
            ws.send_text('{"type":"end","padding":"too long"}')
        elif action == "buffer":
            ws.send_bytes(b"\x00" * 2048)
        elif action == "duration":
            ws.send_bytes(_pcm_bytes(0.3))
        else:  # pragma: no cover - defensive
            raise AssertionError(action)
        events = _receive_until(ws, lambda event: event["type"] == "error")
        error_event = events[-1]
        assert error_event["error"]["code"] == expected_code
        assert error_event["error"]["status_code"] == expected_status
        assert error_event["fatal"] is True
        closed = _expect_close(ws)
        assert closed.code == expected_close
    wait_until(
        lambda: app.state.streaming_sessions.active == 0,
        message="limit failure did not release streaming capacity",
    )
    assert not list((files.state / "streaming").glob("**/*"))


def test_idle_session_wall_clock_limit_returns_typed_error(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        streaming={"max_session_duration_seconds": 0.1},
    )
    app = _make_app(files)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        started = ws.receive_json()
        assert started["status"] == "started"
        error_event = ws.receive_json()
        assert error_event["type"] == "error"
        assert error_event["error"]["code"] == "session_duration_exceeded"
        assert error_event["error"]["status_code"] == 422
        closed = _expect_close(ws)
        assert closed.code == 4400
    wait_until(lambda: app.state.streaming_sessions.active == 0)


def test_wall_clock_limit_uses_injected_clock_and_event_timestamps(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        streaming={"max_session_duration_seconds": 5.0},
    )
    clock = MutableClock(1_700_000_000.0)
    app = _make_app(files, clock=clock)
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        started = ws.receive_json()
        assert started["timestamp"] == 1_700_000_000.0
        clock.now += 6.0
        ws.send_bytes(_pcm_bytes(0.1))
        error_event = ws.receive_json()
        assert error_event["type"] == "error"
        assert error_event["error"]["code"] == "session_duration_exceeded"
        assert error_event["timestamp"] == 1_700_000_006.0
        closed = _expect_close(ws)
        assert closed.code == 4400


def test_concurrent_session_limit_and_capacity_reuse(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        streaming={"max_concurrent_sessions": 1},
    )
    app = _make_app(files)
    with TestClient(app) as client:
        with client.websocket_connect(
            "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
        ) as first:
            started = first.receive_json()
            assert started["status"] == "started"
            with client.websocket_connect(
                "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
            ) as second:
                error_event = second.receive_json()
                assert error_event["type"] == "error"
                assert error_event["error"]["code"] == "stream_concurrency_exceeded"
                assert error_event["error"]["status_code"] == 429
                assert error_event["error"]["type"] == "rate_limit_error"
                closed = _expect_close(second)
                assert closed.code == 4429
            first.send_json({"type": "cancel"})
            cancel_events = _receive_until(
                first,
                lambda event: event["type"] == "session.status"
                and event["status"] == "cancelled",
            )
            assert cancel_events[-1]["status"] == "cancelled"
        wait_until(lambda: app.state.streaming_sessions.active == 0)
        with client.websocket_connect(
            "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
        ) as third:
            third_started = third.receive_json()
            assert third_started["status"] == "started"
            third.send_json({"type": "cancel"})
            _receive_until(
                third,
                lambda event: event["type"] == "session.status"
                and event["status"] == "cancelled",
            )
        wait_until(lambda: app.state.streaming_sessions.active == 0)


def test_committed_finals_use_post_processing_seam_and_preserve_raw_text(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    detector = FrameRegionDetector([(0.0, 0.4)])
    app = _make_app(
        files, detector=detector, post_processor=UpperPostProcessor()
    )
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        ws.receive_json()
        ws.send_bytes(_pcm_bytes(0.6))
        ws.send_json({"type": "end"})
        events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "completed",
        )
    final = next(event for event in events if event["type"] == "final")
    raw = final["raw_text"]
    assert raw.startswith("fake worker transcribed")
    assert final["text"] == f"{raw.upper()}!"
    assert final["processing"] == {
        "applied": True,
        "stages": ["upper", "suffix"],
        "processor": "test-upper",
    }
    partial = next(event for event in events if event["type"] == "partial")
    assert partial["text"] == raw
    assert partial["raw_text"] == raw
    summary = next(
        event for event in events if event["type"] == "utterance.summary"
    )
    assert summary["text"] == final["text"]
    assert summary["raw_text"] == raw


def test_post_processor_failure_preserves_raw_text(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    detector = FrameRegionDetector([(0.0, 0.4)])
    app = _make_app(
        files, detector=detector, post_processor=ExplodingPostProcessor()
    )
    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        ws.receive_json()
        ws.send_bytes(_pcm_bytes(0.6))
        ws.send_json({"type": "end"})
        events = _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "completed",
        )
    final = next(event for event in events if event["type"] == "final")
    assert final["text"] == final["raw_text"]
    assert final["text"].startswith("fake worker transcribed")
    assert final["processing"] == {
        "applied": False,
        "stages": ["error"],
        "processor": "exploding",
    }


def test_post_processor_cannot_rewrite_raw_text() -> None:
    result = process_final_text(
        RewritingRawPostProcessor(),
        "worker raw text",
        model_id="fake-echo",
        language="en",
    )
    assert result.raw_text == "worker raw text"
    assert result.text == "worker raw text processed"
    assert result.applied is True
    assert result.stages == ("rewrite",)


def test_streaming_capability_and_limits_are_advertised_in_discovery_and_models(
    tmp_path: Path, worker_url: str
) -> None:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        admin_key=ADMIN_KEY,
        capabilities={"segments": True, "streaming": True},
        streaming={
            "max_frame_bytes": 12345,
            "max_concurrent_sessions": 7,
            "max_pending_utterances": 3,
        },
    )
    control_fake_worker(
        worker_url,
        capabilities={"segments": True, "streaming": True},
    )
    app = _make_app(files)
    with TestClient(app) as client:
        public_discovery = client.get("/.well-known/asr-capabilities")
        assert public_discovery.status_code == 200
        public_body = public_discovery.json()
        streaming = public_body["streaming"]
        assert streaming["supported"] is True
        assert streaming["mode"] == "pseudo_streaming"
        assert streaming["endpoint"] == "/v1/audio/stream"
        assert streaming["protocol_version"] == "1"
        assert streaming["input_formats"] == [
            "pcm_s16le",
            "wav",
            "mp3",
            "m4a",
            "ogg",
            "opus",
            "webm",
            "flac",
        ]
        assert streaming["events"] == [
            "session.status",
            "partial",
            "final",
            "utterance.summary",
            "error",
        ]
        assert streaming["control_messages"] == ["end", "pause", "resume", "cancel"]
        assert streaming["limits"]["max_frame_bytes"] == 12345
        assert streaming["limits"]["max_concurrent_sessions"] == 7
        assert streaming["limits"]["max_pending_utterances"] == 3
        assert public_body["limits"]["streaming"] == streaming["limits"]
        assert any(
            endpoint["path"] == "/v1/audio/stream"
            and endpoint["protocol"] == "websocket"
            for endpoint in public_body["endpoints"]
        )

        models_response = client.get("/v1/models", headers=API_HEADERS)
        assert models_response.status_code == 200
        model = models_response.json()["data"][0]
        assert model["streaming"]["supported"] is True
        assert model["streaming"]["native_worker_streaming"] is True
        assert model["streaming"]["endpoint"] == "/v1/audio/stream"
        assert model["streaming"]["input_formats"] == streaming["input_formats"]
        assert model["streaming"]["limits"] == streaming["limits"]

        capability_response = client.get("/v1/capabilities", headers=API_HEADERS)
        assert capability_response.status_code == 200
        capability_body = capability_response.json()
        assert capability_body["streaming"] == streaming
        assert capability_body["models"][0]["streaming"] == model["streaming"]

        admin_models = client.get("/v1/admin/models", headers=ADMIN_HEADERS)
        assert admin_models.status_code == 200
        admin_entry = admin_models.json()["data"][0]
        assert admin_entry["streaming"] == model["streaming"]

    with TestClient(app) as client, client.websocket_connect(
        "/v1/audio/stream?model=fake-echo", headers=API_HEADERS
    ) as ws:
        started = ws.receive_json()
        assert started["native_worker_streaming"] is True
        assert started["limits"]["max_frame_bytes"] == 12345
        ws.send_json({"type": "cancel"})
        _receive_until(
            ws,
            lambda event: event["type"] == "session.status"
            and event["status"] == "cancelled",
        )
