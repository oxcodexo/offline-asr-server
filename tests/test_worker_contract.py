from __future__ import annotations

import time
from pathlib import Path

import httpx

from tests.support import (
    control_fake_worker,
    fake_worker_headers,
    fake_worker_last_request,
    write_wav,
)


def transcribe_payload(audio: Path) -> dict[str, object]:
    return {
        "request_id": "worker-contract-test",
        "model": {"id": "fake-echo", "path": "/models/fake-echo"},
        "chunks": [
            {
                "id": "chunk-000",
                "path": str(audio),
                "start": 0.0,
                "end": 0.5,
            }
        ],
        "options": {"language": "en"},
    }


def test_health_and_capabilities_require_the_internal_token(worker_url: str) -> None:
    assert httpx.get(f"{worker_url}/health", timeout=5.0).status_code == 401
    assert httpx.get(f"{worker_url}/capabilities", timeout=5.0).status_code == 401

    health = httpx.get(
        f"{worker_url}/health", headers=fake_worker_headers(), timeout=5.0
    )
    capabilities = httpx.get(
        f"{worker_url}/capabilities", headers=fake_worker_headers(), timeout=5.0
    )

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "version": "0.1.0"}
    assert capabilities.status_code == 200
    body = capabilities.json()
    assert body["worker"] == "fake"
    assert body["supports_segments"] is True
    assert body["supports_language"] is True


def test_transcribe_requires_the_internal_token(worker_url: str, tmp_path: Path) -> None:
    audio = write_wav(
        tmp_path / "clip.wav", seconds=0.5, sample_rate=16_000, channels=1
    )

    response = httpx.post(
        f"{worker_url}/transcribe", json=transcribe_payload(audio), timeout=5.0
    )

    assert response.status_code == 401


def test_transcribe_accepts_prompt_and_temperature_options(
    worker_url: str, tmp_path: Path
) -> None:
    audio = write_wav(
        tmp_path / "clip.wav", seconds=0.5, sample_rate=16_000, channels=1
    )
    payload = transcribe_payload(audio)
    payload["options"] = {
        "language": "en",
        "prompt": "domain terms",
        "temperature": 0.25,
        "adapter_options": {},
    }

    response = httpx.post(
        f"{worker_url}/transcribe",
        json=payload,
        headers=fake_worker_headers(),
        timeout=5.0,
    )

    assert response.status_code == 200, response.text
    last_request = fake_worker_last_request(worker_url)
    assert last_request is not None
    assert last_request["options"]["prompt"] == "domain terms"
    assert last_request["options"]["temperature"] == 0.25


def test_transcribe_rejects_temperature_outside_the_contract_range(
    worker_url: str, tmp_path: Path
) -> None:
    audio = write_wav(
        tmp_path / "clip.wav", seconds=0.5, sample_rate=16_000, channels=1
    )
    payload = transcribe_payload(audio)
    payload["options"] = {"language": "en", "temperature": 1.5}

    response = httpx.post(
        f"{worker_url}/transcribe",
        json=payload,
        headers=fake_worker_headers(),
        timeout=5.0,
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_request"


def test_transcribe_returns_deterministic_chunk_text(
    worker_url: str, tmp_path: Path
) -> None:
    audio = write_wav(
        tmp_path / "clip.wav", seconds=0.5, sample_rate=16_000, channels=1
    )

    response = httpx.post(
        f"{worker_url}/transcribe",
        json=transcribe_payload(audio),
        headers=fake_worker_headers(),
        timeout=5.0,
    )

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["request_id"] == "worker-contract-test"
    assert body["model_id"] == "fake-echo"
    assert body["language"] == "en"
    assert body["chunks"] == [
        {
            "id": "chunk-000",
            "text": "fake worker transcribed chunk-000 from 0.00s to 0.50s",
            "language": "en",
        }
    ]


def test_transcribe_preserves_chunk_order_and_empty_text(
    worker_url: str, tmp_path: Path
) -> None:
    first = write_wav(
        tmp_path / "first.wav", seconds=0.5, sample_rate=16_000, channels=1
    )
    second = write_wav(
        tmp_path / "second.wav", seconds=0.75, sample_rate=16_000, channels=1
    )
    payload = transcribe_payload(first)
    payload["chunks"] = [
        {
            "id": "chunk-000",
            "path": str(first),
            "start": 0.25,
            "end": 0.75,
        },
        {
            "id": "chunk-001",
            "path": str(second),
            "start": 2.0,
            "end": 2.75,
        },
    ]
    control_fake_worker(worker_url, empty_text_indices=[0])

    response = httpx.post(
        f"{worker_url}/transcribe",
        json=payload,
        headers=fake_worker_headers(),
        timeout=5.0,
    )

    assert response.status_code == 200, response.text
    assert response.json()["chunks"] == [
        {"id": "chunk-000", "text": "", "language": "en"},
        {
            "id": "chunk-001",
            "text": "fake worker transcribed chunk-001 from 2.00s to 2.75s",
            "language": "en",
        },
    ]


def test_transcribe_validates_the_audio_shape(worker_url: str, tmp_path: Path) -> None:
    stereo_44k = write_wav(
        tmp_path / "clip.wav", seconds=0.5, sample_rate=44_100, channels=2
    )

    response = httpx.post(
        f"{worker_url}/transcribe",
        json=transcribe_payload(stereo_44k),
        headers=fake_worker_headers(),
        timeout=5.0,
    )

    assert response.status_code == 422
    assert "16 kHz" in response.json()["error"]["message"]


def test_transcribe_validates_the_request_shape(worker_url: str, tmp_path: Path) -> None:
    audio = write_wav(
        tmp_path / "clip.wav", seconds=0.5, sample_rate=16_000, channels=1
    )
    payload = transcribe_payload(audio)
    payload["chunks"] = []

    response = httpx.post(
        f"{worker_url}/transcribe",
        json=payload,
        headers=fake_worker_headers(),
        timeout=5.0,
    )

    assert response.status_code == 422
    assert response.json()["error"]["type"] == "worker_error"
    assert response.json()["error"]["retryable"] is False


def test_fake_worker_supports_injected_delays(worker_url: str, tmp_path: Path) -> None:
    audio = write_wav(
        tmp_path / "clip.wav", seconds=0.5, sample_rate=16_000, channels=1
    )
    control_fake_worker(worker_url, delay_seconds=0.2)

    started = time.monotonic()
    response = httpx.post(
        f"{worker_url}/transcribe",
        json=transcribe_payload(audio),
        headers=fake_worker_headers(),
        timeout=5.0,
    )
    elapsed = time.monotonic() - started

    assert response.status_code == 200
    assert elapsed >= 0.18


def test_fake_worker_supports_injected_failures(worker_url: str, tmp_path: Path) -> None:
    audio = write_wav(
        tmp_path / "clip.wav", seconds=0.5, sample_rate=16_000, channels=1
    )
    control_fake_worker(
        worker_url,
        fail_next=1,
        failure_status=503,
        failure_message="injected worker outage",
    )

    failed = httpx.post(
        f"{worker_url}/transcribe",
        json=transcribe_payload(audio),
        headers=fake_worker_headers(),
        timeout=5.0,
    )
    recovered = httpx.post(
        f"{worker_url}/transcribe",
        json=transcribe_payload(audio),
        headers=fake_worker_headers(),
        timeout=5.0,
    )

    assert failed.status_code == 503
    assert failed.json()["error"]["message"] == "injected worker outage"
    assert failed.json()["error"]["retryable"] is True
    assert recovered.status_code == 200
