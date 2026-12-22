"""WAV helpers for normalized 16 kHz mono audio and chunk slicing."""

from __future__ import annotations

import wave
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

READ_BLOCK_FRAMES = 16_000


class WavError(Exception):
    """The normalized WAV file could not be read or sliced."""


@dataclass(frozen=True)
class WavInfo:
    sample_rate: int
    channels: int
    sample_width: int
    frames: int

    @property
    def duration_seconds(self) -> float:
        return self.frames / self.sample_rate


def inspect_wav(path: Path) -> WavInfo:
    try:
        with wave.open(str(path), "rb") as wav:
            return WavInfo(
                sample_rate=wav.getframerate(),
                channels=wav.getnchannels(),
                sample_width=wav.getsampwidth(),
                frames=wav.getnframes(),
            )
    except (OSError, wave.Error, EOFError) as exc:
        raise WavError(f"could not read WAV file {path}: {exc}") from exc


def validate_normalized_wav(info: WavInfo) -> None:
    if info.channels != 1:
        raise WavError(f"normalized audio must be mono, got {info.channels} channels")
    if info.sample_width != 2:
        raise WavError(
            f"normalized audio must be 16-bit PCM, got {info.sample_width * 8}-bit"
        )
    if info.sample_rate != 16_000:
        raise WavError(
            f"normalized audio must be 16 kHz, got {info.sample_rate} Hz"
        )


def iter_wav_frames(
    path: Path, frame_samples: int, *, pad_last: bool = True
) -> Iterator[NDArray[np.float32]]:
    """Yield normalized float32 frames of ``frame_samples`` samples."""

    if frame_samples <= 0:
        raise ValueError("frame_samples must be positive")
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise WavError("WAV must be mono 16-bit PCM")
            leftover = np.empty(0, dtype=np.float32)
            while True:
                raw = wav.readframes(READ_BLOCK_FRAMES)
                if not raw:
                    break
                samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
                buffer = np.concatenate((leftover, samples))
                offset = 0
                while offset + frame_samples <= len(buffer):
                    yield buffer[offset : offset + frame_samples]
                    offset += frame_samples
                leftover = buffer[offset:]
            if leftover.size:
                if pad_last:
                    padded = np.zeros(frame_samples, dtype=np.float32)
                    padded[: leftover.size] = leftover
                    yield padded
                else:
                    yield leftover
    except (OSError, wave.Error, EOFError) as exc:
        raise WavError(f"could not read WAV file {path}: {exc}") from exc


def write_wav_slice(
    source_path: Path,
    destination_path: Path,
    info: WavInfo,
    start_sample: int,
    end_sample: int,
) -> None:
    """Copy an exact sample range from the normalized WAV to a new WAV file."""

    start_sample = max(0, min(start_sample, info.frames))
    end_sample = max(start_sample, min(end_sample, info.frames))
    bytes_per_frame = info.channels * info.sample_width
    try:
        with wave.open(str(source_path), "rb") as source:
            source.setpos(start_sample)
            remaining = end_sample - start_sample
            with wave.open(str(destination_path), "wb") as destination:
                destination.setnchannels(info.channels)
                destination.setsampwidth(info.sample_width)
                destination.setframerate(info.sample_rate)
                while remaining > 0:
                    block_frames = min(remaining, READ_BLOCK_FRAMES)
                    raw = source.readframes(block_frames)
                    if not raw:
                        break
                    written_frames = len(raw) // bytes_per_frame
                    if written_frames == 0:
                        break
                    destination.writeframesraw(raw)
                    remaining -= written_frames
                destination.writeframes(b"")
    except (OSError, wave.Error, EOFError) as exc:
        raise WavError(f"could not write WAV chunk {destination_path}: {exc}") from exc


def compute_energy_profile(
    path: Path, info: WavInfo, frame_samples: int
) -> NDArray[np.float64]:
    """Return per-frame RMS energy for split-point selection."""

    if frame_samples <= 0:
        raise ValueError("frame_samples must be positive")
    frame_count = max(1, (info.frames + frame_samples - 1) // frame_samples)
    energies = np.zeros(frame_count, dtype=np.float64)
    frame_index = 0
    leftover = np.empty(0, dtype=np.int16)
    try:
        with wave.open(str(path), "rb") as wav:
            if wav.getnchannels() != 1 or wav.getsampwidth() != 2:
                raise WavError("WAV must be mono 16-bit PCM")
            while frame_index < frame_count:
                raw = wav.readframes(frame_samples * 500)
                if not raw:
                    break
                samples = np.frombuffer(raw, dtype="<i2")
                buffer = np.concatenate((leftover, samples))
                full_frames = buffer.size // frame_samples
                if full_frames:
                    usable = buffer[: full_frames * frame_samples]
                    floats = usable.astype(np.float64) / 32768.0
                    reshaped = floats.reshape(full_frames, frame_samples)
                    rms = np.sqrt(np.mean(reshaped * reshaped, axis=1))
                    take = min(full_frames, frame_count - frame_index)
                    energies[frame_index : frame_index + take] = rms[:take]
                    frame_index += take
                leftover = buffer[full_frames * frame_samples :]
            if leftover.size and frame_index < frame_count:
                floats = leftover.astype(np.float64) / 32768.0
                energies[frame_index] = float(np.sqrt(np.mean(floats * floats)))
    except (OSError, wave.Error, EOFError) as exc:
        raise WavError(f"could not compute energy profile for {path}: {exc}") from exc
    return energies
