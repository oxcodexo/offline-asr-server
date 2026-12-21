"""ffmpeg-based audio probing and normalization."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path


class AudioProbeError(Exception):
    """The uploaded file is not decodable audio or has no usable duration."""


class AudioNormalizeError(Exception):
    """ffmpeg could not normalize the uploaded audio."""


def probe_duration(path: Path) -> float:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-select_streams",
        "a:0",
        "-show_entries",
        "format=duration:stream=codec_type,duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AudioProbeError("could not run ffprobe") from exc
    if result.returncode != 0:
        raise AudioProbeError("ffprobe rejected the audio file")

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise AudioProbeError("ffprobe returned invalid output") from exc

    streams = payload.get("streams")
    if not isinstance(streams, list) or not streams:
        raise AudioProbeError("the file has no audio stream")

    duration = _parse_duration(payload.get("format", {}).get("duration"))
    if duration is None:
        for stream in streams:
            duration = _parse_duration(stream.get("duration"))
            if duration is not None:
                break
    if duration is None or duration <= 0:
        raise AudioProbeError("could not determine audio duration")
    return duration


def normalize_to_wav_16k_mono(source: Path, destination: Path) -> None:
    command = [
        "ffmpeg",
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-protocol_whitelist",
        "file",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        "-f",
        "wav",
        str(destination),
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise AudioNormalizeError("could not run ffmpeg") from exc
    if result.returncode != 0:
        raise AudioNormalizeError("ffmpeg could not decode the audio file")
    try:
        size = destination.stat().st_size
    except OSError as exc:
        raise AudioNormalizeError("ffmpeg produced no output") from exc
    if size <= 44:
        raise AudioNormalizeError("ffmpeg produced an empty WAV file")


def _parse_duration(value: object) -> float | None:
    if not isinstance(value, (int, float, str)):
        return None
    try:
        duration = float(value)
    except ValueError:
        return None
    if duration != duration or duration <= 0:
        return None
    return duration
