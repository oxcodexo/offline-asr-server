"""Upload staging and audio normalization."""

from __future__ import annotations

import asyncio
import base64
import binascii
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, cast

from fastapi import UploadFile

from asr_gateway.audio import (
    AudioNormalizeError,
    AudioProbeError,
    NoAudioTrackError,
    normalize_to_wav_16k_mono,
    probe_duration,
)
from asr_gateway.cancellation import raise_if_cancelled
from asr_gateway.errors import ApiError

READ_CHUNK_BYTES = 1024 * 1024
UPLOAD_SUFFIX_PATTERN = re.compile(r"^\.[a-z0-9]{1,8}$")
BlockingRunner = Callable[..., Awaitable[Any]]


async def _to_thread(
    func: Callable[..., Any], *args: Any, **kwargs: Any
) -> Any:
    return await asyncio.to_thread(func, *args, **kwargs)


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
        except NoAudioTrackError:
            raise no_audio_track_error() from None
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


async def validate_job_audio_duration(
    upload_path: Path,
    *,
    max_duration_seconds: float,
    param: str = "file",
    should_cancel: Callable[[], bool] | None = None,
    run_blocking: BlockingRunner = _to_thread,
) -> float:
    """Probe an async job upload and enforce the global duration cap before enqueue."""

    raise_if_cancelled(should_cancel)
    try:
        duration = cast(
            float,
            await run_blocking(
                probe_duration, upload_path, should_cancel=should_cancel
            ),
        )
    except NoAudioTrackError:
        raise no_audio_track_error(param=param) from None
    except AudioProbeError:
        raise unsupported_audio_error(param=param) from None
    raise_if_cancelled(should_cancel)
    _reject_over_job_duration_cap(duration, max_duration_seconds, param=param)
    return duration


async def prepare_job_audio(
    upload_path: Path,
    normalized_path: Path,
    *,
    max_duration_seconds: float,
    param: str = "file",
    should_cancel: Callable[[], bool] | None = None,
    run_blocking: BlockingRunner = _to_thread,
) -> float:
    await validate_job_audio_duration(
        upload_path,
        max_duration_seconds=max_duration_seconds,
        param=param,
        should_cancel=should_cancel,
        run_blocking=run_blocking,
    )
    raise_if_cancelled(should_cancel)
    try:
        await run_blocking(
            normalize_to_wav_16k_mono,
            upload_path,
            normalized_path,
            should_cancel=should_cancel,
        )
    except AudioNormalizeError:
        raise unsupported_audio_error(param=param) from None
    raise_if_cancelled(should_cancel)

    try:
        normalized_duration = cast(
            float,
            await run_blocking(
                probe_duration, normalized_path, should_cancel=should_cancel
            ),
        )
    except AudioProbeError:
        raise ApiError(
            422,
            "The uploaded audio could not be normalized.",
            code="invalid_audio",
            param=param,
        ) from None
    raise_if_cancelled(should_cancel)
    _reject_over_job_duration_cap(
        normalized_duration, max_duration_seconds, param=param
    )
    return normalized_duration


def decode_base64_audio(
    raw: str,
    *,
    max_bytes: int,
    param: str = "audio_base64",
) -> bytes:
    payload = raw.strip()
    if payload.lower().startswith("data:"):
        header, separator, data = payload.partition(",")
        if not separator or ";base64" not in header.lower():
            raise ApiError(
                422,
                "audio must be a base64 string or a base64 data URL.",
                code="invalid_base64",
                param=param,
            )
        payload = data
    compact = "".join(payload.split())
    if not compact:
        raise ApiError(
            422,
            "The base64 audio payload is empty.",
            code="empty_file",
            param=param,
        )
    max_encoded_length = ((max_bytes + 2) // 3) * 4
    if len(compact) > max_encoded_length:
        raise _base64_too_large(max_bytes, param=param)
    try:
        decoded = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        raise ApiError(
            422,
            "audio is not valid base64.",
            code="invalid_base64",
            param=param,
        ) from None
    if len(decoded) > max_bytes:
        raise _base64_too_large(max_bytes, param=param)
    if not decoded:
        raise ApiError(
            422,
            "The base64 audio payload is empty.",
            code="empty_file",
            param=param,
        )
    return decoded


def _base64_too_large(max_bytes: int, *, param: str) -> ApiError:
    return ApiError(
        413,
        f"Decoded audio exceeds the maximum base64 size of {max_bytes} bytes.",
        code="base64_too_large",
        param=param,
    )


def _reject_over_sync_cap(duration: float, limit: float) -> None:
    if duration > limit:
        raise ApiError(
            422,
            f"Audio duration {duration:.1f}s exceeds the synchronous limit of "
            f"{limit:.1f}s. Submit longer audio to POST /v1/jobs.",
            code="sync_duration_exceeded",
            param="file",
        )


def _reject_over_job_duration_cap(
    duration: float, limit: float, *, param: str
) -> None:
    if duration > limit:
        raise ApiError(
            422,
            f"Audio duration {duration:.1f}s exceeds the maximum of {limit:.1f}s.",
            code="duration_exceeded",
            param=param,
        )


def unsupported_audio_error(*, param: str = "file") -> ApiError:
    return ApiError(
        415,
        "Unsupported or undecodable audio file.",
        code="unsupported_audio_format",
        param=param,
    )


def no_audio_track_error(*, param: str = "file") -> ApiError:
    return ApiError(
        422,
        "The uploaded file contains no audio stream.",
        code="no_audio_track",
        param=param,
    )


def safe_suffix(filename: str | None) -> str:
    suffix = Path(filename or "").suffix.lower()
    if UPLOAD_SUFFIX_PATTERN.fullmatch(suffix):
        return suffix
    return ""
