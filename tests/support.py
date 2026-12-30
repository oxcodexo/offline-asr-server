"""Shared test support: config files, generated audio, and fake-worker control."""

from __future__ import annotations

import array
import json
import math
import socket
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from asr_gateway.vad import SpeechRegion
from asr_gateway.wav_io import inspect_wav

API_KEY = "sk-test-key"
ADMIN_KEY = "sk-test-admin-key"
INTERNAL_TOKEN = "test-internal-token"
API_HEADERS = {"Authorization": f"Bearer {API_KEY}"}
ADMIN_HEADERS = {"Authorization": f"Bearer {ADMIN_KEY}"}


class WholeAudioSpeechDetector:
    """Test VAD that treats the entire normalized clip as speech."""

    def detect(self, audio_path: Path) -> list[SpeechRegion]:
        info = inspect_wav(audio_path)
        return [SpeechRegion(start_sample=0, end_sample=info.frames)]


class RegionListDetector:
    """Test VAD returning fixed speech regions expressed in seconds."""

    def __init__(self, regions: list[tuple[float, float]]) -> None:
        self._regions = regions

    def detect(self, audio_path: Path) -> list[SpeechRegion]:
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


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass(frozen=True)
class GatewayFiles:
    config: Path
    secrets: Path
    state: Path
    manifest: Path
    model_path: Path


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return (
            "{ "
            + ", ".join(f"{key} = {_toml_value(item)}" for key, item in value.items())
            + " }"
        )
    raise TypeError(f"unsupported TOML test value: {value!r}")


def write_gateway_files(
    root: Path,
    *,
    worker_url: str,
    sync_max_duration_seconds: float = 120.0,
    sync_max_wait_seconds: float = 300.0,
    max_upload_bytes: int = 200 * 1024 * 1024,
    max_duration_seconds: float = 7200.0,
    max_base64_bytes: int = 10 * 1024 * 1024,
    retention_seconds: float = 7 * 24 * 60 * 60,
    cleanup_interval_seconds: float = 60.0,
    max_queued_jobs_per_model: int = 100,
    url_allowlist: list[str | dict[str, Any]] | None = None,
    url_timeout_seconds: float = 30.0,
    url_max_redirects: int = 0,
    model_id: str = "fake-echo",
    enabled: bool = True,
    languages: list[str] | None = None,
    capabilities: dict[str, bool] | None = None,
    api_keys: list[tuple[str, str] | dict[str, Any]] | None = None,
    admin_key: str | None = None,
    admin_label: str = "admin",
    port: int = 8080,
    ops_port: int | None = None,
    chunk_max_seconds: float = 30.0,
    worker_concurrency: int = 1,
    streaming: dict[str, Any] | None = None,
    models_dir: Path | str | None = None,
) -> GatewayFiles:
    model_path = root / "models" / model_id
    model_path.mkdir(parents=True, exist_ok=True)
    model_languages = ["en", "fr"] if languages is None else languages
    model_capabilities = (
        {"segments": True} if capabilities is None else capabilities
    )

    manifest = root / "models.toml"
    manifest.write_text(
        "[[models]]\n"
        f"id = {json.dumps(model_id)}\n"
        f"enabled = {str(enabled).lower()}\n"
        'adapter = "fake"\n'
        f"path = {json.dumps(str(model_path))}\n"
        f"worker_url = {json.dumps(worker_url)}\n"
        "gpu_ids = [0]\n"
        "gpu_memory_utilization = 0.9\n"
        "tensor_parallel_size = 1\n"
        f"chunk_max_seconds = {chunk_max_seconds!r}\n"
        f"worker_concurrency = {worker_concurrency}\n"
        f"languages = {_toml_value(model_languages)}\n"
        f"capabilities = {_toml_value(model_capabilities)}\n",
        encoding="utf-8",
    )

    state = root / "state"
    config = root / "gateway.toml"
    ops_section = ""
    if ops_port is not None:
        ops_section = (
            "\n[ops]\n"
            'host = "127.0.0.1"\n'
            f"port = {ops_port}\n"
        )
    streaming_section = ""
    if streaming is not None:
        streaming_section = (
            "\n[streaming]\n"
            + "".join(
                f"{key} = {_toml_value(value)}\n"
                for key, value in streaming.items()
            )
        )
    allowlist = [] if url_allowlist is None else url_allowlist
    models_dir_line = (
        ""
        if models_dir is None
        else f"models_dir = {json.dumps(str(models_dir))}\n"
    )
    config.write_text(
        "[server]\n"
        'host = "127.0.0.1"\n'
        f"port = {port}\n"
        f"{ops_section}"
        "\n[state]\n"
        f"directory = {json.dumps(str(state))}\n"
        "\n[limits]\n"
        f"sync_max_duration_seconds = {sync_max_duration_seconds!r}\n"
        f"sync_max_wait_seconds = {sync_max_wait_seconds!r}\n"
        f"max_upload_bytes = {max_upload_bytes}\n"
        f"max_duration_seconds = {max_duration_seconds!r}\n"
        f"max_base64_bytes = {max_base64_bytes}\n"
        "\n[jobs]\n"
        f"retention_seconds = {retention_seconds!r}\n"
        f"cleanup_interval_seconds = {cleanup_interval_seconds!r}\n"
        f"max_queued_jobs_per_model = {max_queued_jobs_per_model}\n"
        "\n[url_fetch]\n"
        f"allowlist = {_toml_value(allowlist)}\n"
        f"timeout_seconds = {url_timeout_seconds!r}\n"
        f"max_redirects = {url_max_redirects}\n"
        "\n[worker]\n"
        "request_timeout_seconds = 30.0\n"
        f"{streaming_section}"
        "\n[manifest]\n"
        f"path = {json.dumps(str(manifest))}\n"
        f"{models_dir_line}",
        encoding="utf-8",
    )

    if api_keys is None:
        api_keys = [("tests", API_KEY)]
    key_entries: list[dict[str, Any]] = []
    for api_key in api_keys:
        if isinstance(api_key, tuple):
            label, key = api_key
            key_entries.append({"label": label, "key": key})
        else:
            key_entries.append(api_key)
    secrets = root / "secrets.toml"
    write_secrets_file(
        secrets,
        keys=key_entries,
        admin_key=admin_key,
        admin_label=admin_label,
    )

    return GatewayFiles(
        config=config,
        secrets=secrets,
        state=state,
        manifest=manifest,
        model_path=model_path,
    )


def write_secrets_file(
    path: Path,
    *,
    keys: list[dict[str, Any]],
    admin_key: str | None = None,
    admin_label: str = "admin",
    internal_token: str = INTERNAL_TOKEN,
) -> None:
    rendered_keys: list[str] = []
    for api_key in keys:
        fields = [
            f"label = {json.dumps(api_key['label'])}",
            f"key = {json.dumps(api_key['key'])}",
        ]
        if api_key.get("allowed_models") is not None:
            fields.append(
                f"allowed_models = {json.dumps(api_key['allowed_models'])}"
            )
        if api_key.get("rate_limit_per_minute") is not None:
            fields.append(
                f"rate_limit_per_minute = {api_key['rate_limit_per_minute']}"
            )
        rendered_keys.append("  { " + ", ".join(fields) + " }")
    admin_section = ""
    if admin_key is not None:
        admin_section = (
            "\n[admin]\n"
            f"label = {json.dumps(admin_label)}\n"
            f"key = {json.dumps(admin_key)}\n"
        )
    path.write_text(
        "[api]\n"
        "keys = [\n"
        + ",\n".join(rendered_keys)
        + "\n]\n"
        "\n[worker]\n"
        f"internal_token = {json.dumps(internal_token)}\n"
        + admin_section,
        encoding="utf-8",
    )


def write_wav(
    path: Path,
    *,
    seconds: float = 1.0,
    sample_rate: int = 44_100,
    channels: int = 2,
) -> Path:
    frame_count = int(seconds * sample_rate)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(channels)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * frame_count * channels)
    return path


def write_pcm_wav(
    path: Path, samples: list[float], *, sample_rate: int = 16_000
) -> Path:
    pcm = array.array(
        "h",
        (max(-32768, min(32767, int(round(value * 32767)))) for value in samples),
    )
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return path


def speech_like_sample(seconds: float) -> float:
    """Deterministic amplitude-modulated tone that Silero VAD detects as speech."""

    carrier = math.sin(2 * math.pi * 200 * seconds)
    envelope = 0.5 + 0.5 * math.sin(2 * math.pi * 4 * seconds)
    return 0.5 * carrier * envelope


def write_speech_like_wav(
    path: Path,
    *,
    duration_seconds: float,
    speech_intervals: list[tuple[float, float]],
    sample_rate: int = 16_000,
) -> Path:
    frame_count = round(duration_seconds * sample_rate)
    samples: list[float] = []
    for index in range(frame_count):
        seconds = index / sample_rate
        if any(start <= seconds < end for start, end in speech_intervals):
            samples.append(speech_like_sample(seconds))
        else:
            samples.append(0.0)
    return write_pcm_wav(path, samples, sample_rate=sample_rate)


def generate_audio(path: Path, *, seconds: float = 1.0, audio_format: str = "wav") -> Path:
    if audio_format == "wav":
        return write_wav(path, seconds=seconds)
    source = path.with_suffix(".source.wav")
    write_wav(source, seconds=seconds)
    codecs = {
        "mp3": "libmp3lame",
        "m4a": "aac",
        "ogg": "libopus",
        "opus": "libopus",
        "webm": "libopus",
        "flac": "flac",
    }
    codec = codecs[audio_format]
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(source),
            "-c:a",
            codec,
            str(path),
        ],
        check=True,
    )
    source.unlink(missing_ok=True)
    return path


def fake_worker_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {INTERNAL_TOKEN}"}


def _fake_worker_request(method: str, url: str, **kwargs: Any) -> Any:
    response = httpx.request(
        method,
        url,
        headers=fake_worker_headers(),
        timeout=5.0,
        **kwargs,
    )
    response.raise_for_status()
    return response.json()


def reset_fake_worker(url: str) -> None:
    _fake_worker_request("DELETE", f"{url}/_control")


def control_fake_worker(url: str, **settings: object) -> None:
    _fake_worker_request("POST", f"{url}/_control", json=settings)


def block_fake_worker(url: str, *, enabled: bool = True) -> None:
    control_fake_worker(url, block_all=enabled)


def release_fake_worker(url: str, *, count: int | None = None) -> dict[str, Any]:
    result: dict[str, Any] = _fake_worker_request(
        "POST", f"{url}/_control/release", json={"count": count}
    )
    return result


def fake_worker_last_request(url: str) -> dict[str, Any] | None:
    payload: dict[str, Any] = _fake_worker_request(
        "GET", f"{url}/_control/last-request"
    )
    last_request: dict[str, Any] | None = payload["last_request"]
    return last_request


def fake_worker_state(url: str) -> dict[str, Any]:
    payload: dict[str, Any] = _fake_worker_request("GET", f"{url}/_control")
    return payload


def assert_no_files(directory: Path) -> None:
    ignored = {"control.sqlite3", "control.sqlite3-wal", "control.sqlite3-shm"}
    files = [
        path
        for path in directory.rglob("*")
        if path.is_file() and path.name not in ignored
    ]
    assert not files, f"staging files were not cleaned up: {files}"


def post_transcription(
    base_url: str,
    audio: Path,
    *,
    request_id: str,
    model_id: str = "fake-echo",
    timeout: float = 15.0,
) -> httpx.Response:
    return httpx.post(
        f"{base_url}/v1/audio/transcriptions",
        headers={**API_HEADERS, "X-Request-ID": request_id},
        files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
        data={"model": model_id},
        timeout=timeout,
        trust_env=False,
    )


def submit_job(
    base_url: str,
    audio: Path,
    *,
    model_id: str = "fake-echo",
    timeout: float = 10.0,
    request_id: str | None = None,
) -> httpx.Response:
    headers = dict(API_HEADERS)
    if request_id is not None:
        headers["X-Request-ID"] = request_id
    return httpx.post(
        f"{base_url}/v1/jobs",
        headers=headers,
        files={"file": (audio.name, audio.read_bytes(), "audio/wav")},
        data={"model": model_id},
        timeout=timeout,
        trust_env=False,
    )


def fetch_job(base_url: str, job_id: str) -> dict[str, Any]:
    response = httpx.get(
        f"{base_url}/v1/jobs/{job_id}",
        headers=API_HEADERS,
        timeout=5.0,
        trust_env=False,
    )
    assert response.status_code == 200, response.text
    return dict(response.json())


def cancel_job(base_url: str, job_id: str) -> httpx.Response:
    return httpx.post(
        f"{base_url}/v1/jobs/{job_id}/cancel",
        headers=API_HEADERS,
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
