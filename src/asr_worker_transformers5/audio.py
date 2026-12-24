"""Decode normalized 16 kHz mono WAV chunk files into float32 waveforms."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from asr_contracts import WorkerChunk
from asr_worker_transformers5.adapters import DecodedChunk
from asr_worker_transformers5.errors import InvalidAudioError
from asr_worker_transformers5.parsing import SAMPLE_RATE

SAMPLE_WIDTH_BYTES = 2
DURATION_TOLERANCE_SECONDS = 0.05


def decode_chunk_wav(chunk: WorkerChunk) -> DecodedChunk:
    """Validate and decode one normalized WAV chunk without modifying it."""

    path = Path(chunk.path)
    if not path.is_file():
        raise InvalidAudioError(f"chunk {chunk.id} file does not exist")
    try:
        with wave.open(str(path), "rb") as wav:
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

    waveform = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    duration = frame_count / SAMPLE_RATE
    expected_duration = chunk.end - chunk.start
    if abs(duration - expected_duration) > DURATION_TOLERANCE_SECONDS:
        raise InvalidAudioError(
            f"chunk {chunk.id} spans {chunk.start:.3f}s to {chunk.end:.3f}s "
            f"but file duration is {duration:.3f}s"
        )
    return DecodedChunk(
        id=chunk.id,
        start=chunk.start,
        end=chunk.end,
        duration=duration,
        waveform=waveform,
    )


__all__ = ["SAMPLE_RATE", "decode_chunk_wav"]
