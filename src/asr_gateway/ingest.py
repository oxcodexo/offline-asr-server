"""Upload staging and audio normalization."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from fastapi import UploadFile

from asr_gateway.audio import (
    AudioNormalizeError,
    AudioProbeError,
    normalize_to_wav_16k_mono,
    probe_duration,
)
from asr_gateway.errors import ApiError

READ_CHUNK_BYTES = 1024 * 1024
UPLOAD_SUFFIX_PATTERN = re.compile(r"^\.[a-z0-9]{1,8}$")


async def save_upload(upload: UploadFile, destination: Path, max_bytes: int) -> None:
    total = 0
    with destination.open("wb") as output:
        while True:
            chunk = await upload.read(READ_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ApiError(
                    413,
                    f"Uploaded file exceeds the maximum size of {max_bytes} bytes.",
                    code="file_too_large",
                    param="file",
                )
            output.write(chunk)
    if total == 0:
        raise ApiError(
            422,
            "The uploaded file is empty.",
            code="empty_file",
            param="file",
        )


async def prepare_audio(
    upload_path: Path,
    normalized_path: Path,
    *,
    sync_max_duration_seconds: float,
) -> float:
    try:
        try:
            upload_duration = await asyncio.to_thread(probe_duration, upload_path)
        except AudioProbeError:
            raise unsupported_audio_error() from None
        _reject_over_sync_cap(upload_duration, sync_max_duration_seconds)
        try:
            await asyncio.to_thread(
                normalize_to_wav_16k_mono, upload_path, normalized_path
            )
        except AudioNormalizeError:
            raise unsupported_audio_error() from None
    finally:
        upload_path.unlink(missing_ok=True)

    try:
        normalized_duration = await asyncio.to_thread(probe_duration, normalized_path)
    except AudioProbeError:
        raise ApiError(
            422,
            "The uploaded audio could not be normalized.",
            code="invalid_audio",
            param="file",
        ) from None
    _reject_over_sync_cap(normalized_duration, sync_max_duration_seconds)
    return normalized_duration


def _reject_over_sync_cap(duration: float, limit: float) -> None:
    if duration > limit:
        raise ApiError(
            422,
            f"Audio duration {duration:.1f}s exceeds the synchronous limit of "
            f"{limit:.1f}s. Submit longer audio to POST /v1/jobs.",
            code="sync_duration_exceeded",
            param="file",
        )


def unsupported_audio_error() -> ApiError:
    return ApiError(
        415,
        "Unsupported or undecodable audio file.",
        code="unsupported_audio_format",
        param="file",
    )


def safe_suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if UPLOAD_SUFFIX_PATTERN.fullmatch(suffix):
        return suffix
    return ""
