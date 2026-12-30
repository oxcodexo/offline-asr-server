"""ffmpeg-based audio probing and normalization."""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

from asr_gateway.cancellation import raise_if_cancelled

WAV_HEADER_BYTES = 44


class AudioProbeError(Exception):
    """The uploaded file is not decodable audio or has no usable duration."""


class NoAudioTrackError(AudioProbeError):
    """The uploaded media container has no audio stream."""


class AudioNormalizeError(Exception):
    """ffmpeg could not normalize the uploaded audio."""


def probe_duration(
    path: Path,
    *,
    should_cancel: Callable[[], bool] | None = None,
) -> float:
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
    result = _run_command(
        command,
        timeout=60,
        error=AudioProbeError,
        message="ffprobe could not read the audio file",
        should_cancel=should_cancel,
    )

    try:
        payload = json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise AudioProbeError("ffprobe returned invalid output") from exc

    streams = payload.get("streams")
    if not isinstance(streams, list) or not streams:
        raise NoAudioTrackError("the file has no audio stream")

    duration = _parse_duration(payload.get("format", {}).get("duration"))
    if duration is None:
        for stream in streams:
            duration = _parse_duration(stream.get("duration"))
            if duration is not None:
                break
    if duration is None:
        raise AudioProbeError("could not determine audio duration")
    return duration


def normalize_to_wav_16k_mono(
    source: Path,
    destination: Path,
    *,
    should_cancel: Callable[[], bool] | None = None,
) -> None:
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
    _run_command(
        command,
        timeout=600,
        error=AudioNormalizeError,
        message="ffmpeg could not decode the audio file",
        should_cancel=should_cancel,
    )
    try:
        size = destination.stat().st_size
    except OSError as exc:
        raise AudioNormalizeError("ffmpeg produced no output") from exc
    if size <= WAV_HEADER_BYTES:
        raise AudioNormalizeError("ffmpeg produced an empty WAV file")


def _run_command(
    command: list[str],
    *,
    timeout: float,
    error: type[Exception],
    message: str,
    should_cancel: Callable[[], bool] | None = None,
) -> subprocess.CompletedProcess[str]:
    if should_cancel is not None:
        return _run_cancellable_command(
            command,
            timeout=timeout,
            error=error,
            message=message,
            should_cancel=should_cancel,
        )
    try:
        result = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise error(message) from exc
    if result.returncode != 0:
        raise error(message)
    return result


def _run_cancellable_command(
    command: list[str],
    *,
    timeout: float,
    error: type[Exception],
    message: str,
    should_cancel: Callable[[], bool],
) -> subprocess.CompletedProcess[str]:
    raise_if_cancelled(should_cancel)
    started = time.monotonic()
    try:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except OSError as exc:
        raise error(message) from exc
    try:
        while True:
            raise_if_cancelled(should_cancel)
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                raise subprocess.TimeoutExpired(command, timeout)
            try:
                stdout, stderr = process.communicate(timeout=min(0.05, remaining))
                break
            except subprocess.TimeoutExpired:
                continue
    except subprocess.TimeoutExpired as exc:
        _stop_process(process)
        raise error(message) from exc
    except BaseException:
        _stop_process(process)
        raise
    if process.returncode != 0:
        raise error(message)
    return subprocess.CompletedProcess(command, process.returncode, stdout, stderr)


def _stop_process(process: subprocess.Popen[str]) -> None:
    if process.poll() is not None:
        return
    with suppress(ProcessLookupError):
        process.terminate()
    try:
        process.communicate(timeout=1.0)
    except subprocess.TimeoutExpired:
        with suppress(ProcessLookupError):
            process.kill()
        process.communicate()


def _parse_duration(value: object) -> float | None:
    if not isinstance(value, (int, float, str)):
        return None
    try:
        duration = float(value)
    except ValueError:
        return None
    if math.isnan(duration) or duration <= 0:
        return None
    return duration
