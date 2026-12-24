"""Validate normalized 16 kHz mono WAV chunks and keep their audio bytes."""

from __future__ import annotations

import io
import wave
from dataclasses import dataclass
from pathlib import Path

from asr_contracts import WorkerChunk
from asr_worker_vllm.errors import InvalidAudioError

SAMPLE_RATE = 16_000
SAMPLE_WIDTH_BYTES = 2
DURATION_TOLERANCE_SECONDS = 0.05


@dataclass(frozen=True)
class ChunkAudio:
    id: str
    start: float
    end: float
    duration: float
    audio_bytes: bytes


def validate_chunk_audio(chunk: WorkerChunk) -> ChunkAudio:
    """Validate one normalized WAV chunk without modifying the state file."""

    path = Path(chunk.path)
    if not path.is_file():
        raise InvalidAudioError(f"chunk {chunk.id} file does not exist")
    try:
        data = path.read_bytes()
    except OSError:
        raise InvalidAudioError(f"chunk {chunk.id} file could not be read") from None
    try:
        with wave.open(io.BytesIO(data), "rb") as wav:
            frame_rate = wav.getframerate()
            if frame_rate != SAMPLE_RATE:
                raise InvalidAudioError(
                    f"chunk {chunk.id} must be 16 kHz, got {frame_rate} Hz"
                )
            channels = wav.getnchannels()
            if channels != 1:
                raise InvalidAudioError(
                    f"chunk {chunk.id} must be mono, got {channels} channels"
                )
            sample_width = wav.getsampwidth()
            if sample_width != SAMPLE_WIDTH_BYTES:
                raise InvalidAudioError(
                    f"chunk {chunk.id} must be 16-bit PCM WAV, "
                    f"got {sample_width * 8}-bit samples"
                )
            frame_count = wav.getnframes()
            raw = wav.readframes(frame_count)
    except InvalidAudioError:
        raise
    except (OSError, wave.Error, EOFError):
        raise InvalidAudioError(f"chunk {chunk.id} is not a valid WAV file") from None

    expected_bytes = frame_count * SAMPLE_WIDTH_BYTES
    if len(raw) != expected_bytes or frame_count <= 0:
        raise InvalidAudioError(f"chunk {chunk.id} contains invalid WAV sample data")

    duration = frame_count / SAMPLE_RATE
    expected_duration = chunk.end - chunk.start
    if abs(duration - expected_duration) > DURATION_TOLERANCE_SECONDS:
        raise InvalidAudioError(
            f"chunk {chunk.id} spans {chunk.start:.3f}s to {chunk.end:.3f}s "
            f"but file duration is {duration:.3f}s"
        )
    return ChunkAudio(
        id=chunk.id,
        start=chunk.start,
        end=chunk.end,
        duration=duration,
        audio_bytes=data,
    )


__all__ = ["ChunkAudio", "SAMPLE_RATE", "validate_chunk_audio"]
