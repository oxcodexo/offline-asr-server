from __future__ import annotations

from pathlib import Path
from typing import cast

import httpx
import pytest
from fastapi.testclient import TestClient

from asr_gateway import create_app
from asr_gateway.formats import format_srt_timestamp, format_vtt_timestamp
from tests.support import (
    GatewayFiles,
    RegionListDetector,
    WholeAudioSpeechDetector,
    assert_no_files,
    control_fake_worker,
    fake_worker_last_request,
    fake_worker_state,
    generate_audio,
    write_gateway_files,
    write_pcm_wav,
)

MULTI_REGIONS = [(0.5, 1.5), (2.0, 4.5), (5.0, 6.0)]
MULTI_CHUNK_TEXTS = [
    "fake worker transcribed chunk-000 from 0.50s to 1.50s",
    "fake worker transcribed chunk-001 from 2.00s to 3.25s",
    "fake worker transcribed chunk-002 from 3.25s to 4.50s",
    "fake worker transcribed chunk-003 from 5.00s to 6.00s",
]
MULTI_CHUNK_TEXT = " ".join(MULTI_CHUNK_TEXTS)
GOLDEN_SRT = (
    "1\n"
    "00:00:00,500 --> 00:00:01,500\n"
    f"{MULTI_CHUNK_TEXTS[0]}\n"
    "\n"
    "2\n"
    "00:00:02,000 --> 00:00:03,250\n"
    f"{MULTI_CHUNK_TEXTS[1]}\n"
    "\n"
    "3\n"
    "00:00:03,250 --> 00:00:04,500\n"
    f"{MULTI_CHUNK_TEXTS[2]}\n"
    "\n"
    "4\n"
    "00:00:05,000 --> 00:00:06,000\n"
    f"{MULTI_CHUNK_TEXTS[3]}\n"
)
GOLDEN_VTT = (
    "WEBVTT\n"
    "\n"
    "00:00:00.500 --> 00:00:01.500\n"
    f"{MULTI_CHUNK_TEXTS[0]}\n"
    "\n"
    "00:00:02.000 --> 00:00:03.250\n"
    f"{MULTI_CHUNK_TEXTS[1]}\n"
    "\n"
    "00:00:03.250 --> 00:00:04.500\n"
    f"{MULTI_CHUNK_TEXTS[2]}\n"
    "\n"
    "00:00:05.000 --> 00:00:06.000\n"
    f"{MULTI_CHUNK_TEXTS[3]}\n"
)


def post_audio(
    client: TestClient,
    headers: dict[str, str],
    audio: Path,
    *,
    response_format: str | None = None,
    language: str | None = None,
) -> httpx.Response:
    data: dict[str, str] = {"model": "fake-echo"}
    if response_format is not None:
        data["response_format"] = response_format
    if language is not None:
        data["language"] = language
    return cast(
        httpx.Response,
        client.post(
            "/v1/audio/transcriptions",
            headers=headers,
            files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
            data=data,
        ),
    )


def make_multi_client(
    tmp_path: Path,
    worker_url: str,
    *,
    chunk_max_seconds: float = 2.0,
) -> tuple[TestClient, GatewayFiles]:
    files = write_gateway_files(
        tmp_path,
        worker_url=worker_url,
        chunk_max_seconds=chunk_max_seconds,
    )
    app = create_app(
        files.config,
        files.secrets,
        vad_detector=RegionListDetector(MULTI_REGIONS),
    )
    return TestClient(app), files


def test_timestamp_formatting_handles_hours_and_rounding() -> None:
    assert format_srt_timestamp(0.5) == "00:00:00,500"
    assert format_srt_timestamp(3661.2344) == "01:01:01,234"
    assert format_vtt_timestamp(59.9996) == "00:01:00.000"
    assert format_vtt_timestamp(3661.2344) == "01:01:01.234"


def test_all_five_formats_from_multi_chunk_results(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=6.0)
    client, files = make_multi_client(tmp_path, worker_url)

    with client:
        json_response = post_audio(client, auth_headers, audio, response_format="json")
        text_response = post_audio(client, auth_headers, audio, response_format="text")
        verbose_response = post_audio(
            client, auth_headers, audio, response_format="verbose_json"
        )
        srt_response = post_audio(client, auth_headers, audio, response_format="srt")
        vtt_response = post_audio(client, auth_headers, audio, response_format="vtt")

    assert json_response.status_code == 200, json_response.text
    assert json_response.json() == {"text": MULTI_CHUNK_TEXT}

    assert text_response.status_code == 200, text_response.text
    assert text_response.headers["content-type"].startswith("text/plain")
    assert text_response.text == MULTI_CHUNK_TEXT

    assert verbose_response.status_code == 200, verbose_response.text
    verbose = verbose_response.json()
    assert verbose["task"] == "transcribe"
    assert verbose["language"] == "en"
    assert verbose["duration"] == pytest.approx(6.0, abs=0.05)
    assert verbose["text"] == MULTI_CHUNK_TEXT
    segments = verbose["segments"]
    assert len(segments) == 4
    expected_offsets = [
        (0.5, 1.5),
        (2.0, 3.25),
        (3.25, 4.5),
        (5.0, 6.0),
    ]
    for segment, (start, end), expected_text in zip(
        segments, expected_offsets, MULTI_CHUNK_TEXTS, strict=True
    ):
        assert {
            "id",
            "seek",
            "start",
            "end",
            "text",
            "tokens",
            "temperature",
            "avg_logprob",
            "compression_ratio",
            "no_speech_prob",
        } <= set(segment)
        assert segment["id"] == segments.index(segment)
        assert isinstance(segment["seek"], int)
        assert segment["tokens"] == []
        assert segment["temperature"] == 0.0
        assert segment["start"] == pytest.approx(start, abs=1e-3)
        assert segment["end"] == pytest.approx(end, abs=1e-3)
        assert segment["text"] == expected_text
    previous_end = 0.0
    for segment in segments:
        assert segment["start"] < segment["end"]
        assert segment["start"] >= previous_end - 1e-6
        assert segment["end"] <= verbose["duration"] + 1e-6
        previous_end = segment["end"]
    # Silence gap before chunk-001 and the mid-speech split between 001/002.
    assert segments[0]["end"] == pytest.approx(1.5, abs=1e-3)
    assert segments[1]["start"] == pytest.approx(2.0, abs=1e-3)
    assert segments[1]["end"] == pytest.approx(segments[2]["start"], abs=1e-6)
    assert segments[1]["end"] == pytest.approx(3.25, abs=1e-3)

    assert srt_response.status_code == 200, srt_response.text
    assert srt_response.headers["content-type"].startswith("text/plain")
    assert srt_response.text == GOLDEN_SRT

    assert vtt_response.status_code == 200, vtt_response.text
    assert vtt_response.headers["content-type"].startswith("text/plain")
    assert vtt_response.text == GOLDEN_VTT

    assert fake_worker_state(worker_url)["request_count"] == 5
    assert_no_files(files.state)


def test_sync_request_sends_the_ordered_chunk_list_in_one_call(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=6.0)
    client, files = make_multi_client(tmp_path, worker_url)

    with client:
        response = post_audio(client, auth_headers, audio, response_format="verbose_json")

    assert response.status_code == 200, response.text
    assert fake_worker_state(worker_url)["request_count"] == 1
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    chunks = last_request["chunks"]
    assert [chunk["id"] for chunk in chunks] == [
        "chunk-000",
        "chunk-001",
        "chunk-002",
        "chunk-003",
    ]
    assert [(chunk["start"], chunk["end"]) for chunk in chunks] == pytest.approx(
        [(0.5, 1.5), (2.0, 3.25), (3.25, 4.5), (5.0, 6.0)], abs=1e-3
    )
    assert all(chunk["path"].endswith(f"{chunk['id']}.wav") for chunk in chunks)
    assert all(chunk["end"] - chunk["start"] <= 2.0 + 1e-6 for chunk in chunks)
    assert last_request["options"]["language"] is None
    assert_no_files(files.state)


def test_manifest_chunk_cap_override_is_respected(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=6.0)
    files_default = write_gateway_files(
        tmp_path / "default", worker_url=worker_url, chunk_max_seconds=30.0
    )
    files_small = write_gateway_files(
        tmp_path / "small", worker_url=worker_url, chunk_max_seconds=2.0
    )
    default_app = create_app(
        files_default.config,
        files_default.secrets,
        vad_detector=WholeAudioSpeechDetector(),
    )
    small_app = create_app(
        files_small.config,
        files_small.secrets,
        vad_detector=WholeAudioSpeechDetector(),
    )

    with TestClient(default_app) as default_client:
        default_response = post_audio(
            default_client, auth_headers, audio, response_format="verbose_json"
        )
    with TestClient(small_app) as small_client:
        small_response = post_audio(
            small_client, auth_headers, audio, response_format="verbose_json"
        )

    assert default_response.status_code == 200, default_response.text
    default_segments = default_response.json()["segments"]
    assert len(default_segments) == 1
    assert default_segments[0]["start"] == pytest.approx(0.0, abs=1e-3)
    assert default_segments[0]["end"] == pytest.approx(6.0, abs=0.05)

    assert small_response.status_code == 200, small_response.text
    small_segments = small_response.json()["segments"]
    assert len(small_segments) == 3
    for segment in small_segments:
        assert segment["end"] - segment["start"] <= 2.0 + 1e-6
    assert small_segments[0]["start"] == pytest.approx(0.0, abs=1e-3)
    assert small_segments[-1]["end"] == pytest.approx(6.0, abs=0.05)


def test_language_hint_is_reported_when_used(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=1.0)
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = create_app(
        files.config,
        files.secrets,
        vad_detector=RegionListDetector([(0.0, 1.0)]),
    )

    with TestClient(app) as client:
        response = post_audio(
            client,
            auth_headers,
            audio,
            response_format="verbose_json",
            language="fr",
        )

    assert response.status_code == 200, response.text
    assert response.json()["language"] == "fr"


def test_no_detected_speech_returns_empty_transcript_without_worker(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = create_app(files.config, files.secrets)
    audio = write_pcm_wav(tmp_path / "silence.wav", [0.0] * (16_000 * 2))

    with TestClient(app) as client:
        verbose = post_audio(
            client, auth_headers, audio, response_format="verbose_json"
        )
        json_response = post_audio(client, auth_headers, audio, response_format="json")
        text_response = post_audio(client, auth_headers, audio, response_format="text")
        srt_response = post_audio(client, auth_headers, audio, response_format="srt")
        vtt_response = post_audio(client, auth_headers, audio, response_format="vtt")

    assert verbose.status_code == 200, verbose.text
    body = verbose.json()
    assert body["task"] == "transcribe"
    assert body["language"] is None
    assert body["duration"] == pytest.approx(2.0, abs=0.05)
    assert body["text"] == ""
    assert body["segments"] == []
    assert json_response.status_code == 200
    assert json_response.json() == {"text": ""}
    assert text_response.status_code == 200
    assert text_response.text == ""
    assert srt_response.status_code == 200
    assert srt_response.text == ""
    assert vtt_response.status_code == 200
    assert vtt_response.text == ""
    assert fake_worker_state(worker_url)["request_count"] == 0
    assert_no_files(files.state)


def test_worker_with_no_usable_text_rejects_segment_formats(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=1.0)
    files = write_gateway_files(tmp_path, worker_url=worker_url)
    app = create_app(
        files.config,
        files.secrets,
        vad_detector=RegionListDetector([(0.0, 1.0)]),
    )
    control_fake_worker(worker_url, empty_text=True)

    with TestClient(app) as client:
        rejected = {
            fmt: post_audio(client, auth_headers, audio, response_format=fmt)
            for fmt in ("verbose_json", "srt", "vtt")
        }
        json_response = post_audio(client, auth_headers, audio, response_format="json")
        text_response = post_audio(client, auth_headers, audio, response_format="text")

    for fmt, response in rejected.items():
        assert response.status_code == 422, (fmt, response.text)
        error = response.json()["error"]
        assert error["code"] == "segments_unavailable"
        assert error["param"] == "response_format"
        assert "no usable segment" in error["message"]
    assert json_response.status_code == 200
    assert json_response.json() == {"text": ""}
    assert text_response.status_code == 200
    assert text_response.text == ""
    assert fake_worker_state(worker_url)["request_count"] == 5
    assert_no_files(files.state)


def test_empty_per_chunk_text_is_not_replaced_with_invented_text(
    tmp_path: Path,
    worker_url: str,
    auth_headers: dict[str, str],
) -> None:
    audio = generate_audio(tmp_path / "clip.wav", seconds=6.0)
    client, files = make_multi_client(tmp_path, worker_url)
    control_fake_worker(worker_url, empty_text_indices=[1])

    with client:
        verbose_response = post_audio(
            client, auth_headers, audio, response_format="verbose_json"
        )
        srt_response = post_audio(client, auth_headers, audio, response_format="srt")

    assert verbose_response.status_code == 200, verbose_response.text
    body = verbose_response.json()
    segments = body["segments"]
    assert [segment["text"] for segment in segments] == [
        MULTI_CHUNK_TEXTS[0],
        MULTI_CHUNK_TEXTS[2],
        MULTI_CHUNK_TEXTS[3],
    ]
    assert [segment["start"] for segment in segments] == pytest.approx(
        [0.5, 3.25, 5.0], abs=1e-3
    )
    assert body["text"] == " ".join(segment["text"] for segment in segments)
    assert "chunk-001" not in body["text"]

    assert srt_response.status_code == 200, srt_response.text
    assert "1\n00:00:00,500 --> 00:00:01,500" in srt_response.text
    assert "2\n00:00:03,250 --> 00:00:04,500" in srt_response.text
    assert "3\n00:00:05,000 --> 00:00:06,000" in srt_response.text
    assert "chunk-001" not in srt_response.text
    assert_no_files(files.state)
