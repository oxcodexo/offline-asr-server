"""VAD speech grouping and silence-aligned chunk planning/writing."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from asr_gateway.cancellation import raise_if_cancelled
from asr_gateway.vad import SpeechRegion, VoiceActivityDetector
from asr_gateway.wav_io import (
    compute_energy_profile,
    inspect_wav,
    validate_normalized_wav,
    write_wav_slice,
)

ENERGY_FRAME_SAMPLES = 320  # 20 ms at 16 kHz
SPLIT_SEARCH_SAMPLES = 8_000  # 500 ms
MIN_PIECE_SAMPLES = 4_000  # 250 ms


@dataclass(frozen=True)
class AudioChunk:
    id: str
    path: Path
    start: float
    end: float
    start_sample: int
    end_sample: int


def normalize_regions(
    regions: list[SpeechRegion], total_samples: int
) -> list[SpeechRegion]:
    """Clamp, sort, and merge overlapping or touching speech regions."""

    clamped: list[SpeechRegion] = []
    for region in regions:
        start = max(0, min(region.start_sample, total_samples))
        end = max(0, min(region.end_sample, total_samples))
        if end > start:
            clamped.append(SpeechRegion(start_sample=start, end_sample=end))
    clamped.sort(key=lambda region: (region.start_sample, region.end_sample))

    merged: list[SpeechRegion] = []
    for region in clamped:
        if merged and region.start_sample <= merged[-1].end_sample:
            previous = merged[-1]
            merged[-1] = SpeechRegion(
                start_sample=previous.start_sample,
                end_sample=max(previous.end_sample, region.end_sample),
            )
        else:
            merged.append(region)
    return merged


def plan_chunks(
    regions: list[SpeechRegion],
    *,
    total_samples: int,
    sample_rate: int,
    chunk_max_seconds: float,
    energies: NDArray[np.float64] | None = None,
    energy_frame_samples: int = ENERGY_FRAME_SAMPLES,
) -> list[tuple[int, int]]:
    """Return ordered ``(start_sample, end_sample)`` chunk spans."""

    cap_samples = max(1, int(math.floor(chunk_max_seconds * sample_rate)))
    normalized = normalize_regions(regions, total_samples)
    if not normalized:
        return []

    energy_profile = (
        energies if energies is not None else np.empty(0, dtype=np.float64)
    )
    atomic: list[tuple[int, int]] = []
    for region in normalized:
        if region.end_sample - region.start_sample > cap_samples:
            atomic.extend(
                _split_long_region(
                    region.start_sample,
                    region.end_sample,
                    cap_samples,
                    energy_profile,
                    energy_frame_samples,
                )
            )
        else:
            atomic.append((region.start_sample, region.end_sample))

    grouped: list[tuple[int, int]] = []
    for start, end in atomic:
        if grouped and end - grouped[-1][0] <= cap_samples:
            grouped[-1] = (grouped[-1][0], max(grouped[-1][1], end))
        else:
            grouped.append((start, end))
    return grouped


def build_chunks(
    normalized_path: Path,
    output_directory: Path,
    detector: VoiceActivityDetector,
    *,
    chunk_max_seconds: float,
    should_cancel: Callable[[], bool] | None = None,
) -> list[AudioChunk]:
    """Run VAD over normalized audio, write chunk WAVs, and return offsets."""

    raise_if_cancelled(should_cancel)
    info = inspect_wav(normalized_path)
    validate_normalized_wav(info)
    regions = normalize_regions(detector.detect(normalized_path), info.frames)
    raise_if_cancelled(should_cancel)
    if not regions:
        return []

    cap_samples = max(1, int(math.floor(chunk_max_seconds * info.sample_rate)))
    needs_split = any(
        region.end_sample - region.start_sample > cap_samples for region in regions
    )
    energies = (
        compute_energy_profile(normalized_path, info, ENERGY_FRAME_SAMPLES)
        if needs_split
        else None
    )
    spans = plan_chunks(
        regions,
        total_samples=info.frames,
        sample_rate=info.sample_rate,
        chunk_max_seconds=chunk_max_seconds,
        energies=energies,
    )
    raise_if_cancelled(should_cancel)

    output_directory.mkdir(parents=True, exist_ok=True)
    chunks: list[AudioChunk] = []
    for index, (start_sample, end_sample) in enumerate(spans):
        raise_if_cancelled(should_cancel)
        chunk_id = f"chunk-{index:03d}"
        destination = output_directory / f"{chunk_id}.wav"
        write_wav_slice(
            normalized_path, destination, info, start_sample, end_sample
        )
        chunks.append(
            AudioChunk(
                id=chunk_id,
                path=destination,
                start=start_sample / info.sample_rate,
                end=end_sample / info.sample_rate,
                start_sample=start_sample,
                end_sample=end_sample,
            )
        )
    return chunks


def _split_long_region(
    start: int,
    end: int,
    cap_samples: int,
    energies: NDArray[np.float64],
    energy_frame_samples: int,
) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    cursor = start
    while end - cursor > cap_samples:
        remaining = end - cursor
        target = (
            cursor + remaining // 2
            if remaining <= 2 * cap_samples
            else cursor + cap_samples
        )

        min_piece = max(
            1,
            min(MIN_PIECE_SAMPLES, cap_samples, max(1, remaining // 2)),
        )
        range_low = cursor + min_piece
        range_high = min(cursor + cap_samples, end)
        if remaining <= 2 * cap_samples:
            range_low = max(range_low, end - cap_samples)
        search_low = max(range_low, target - SPLIT_SEARCH_SAMPLES)
        search_high = min(range_high, target + SPLIT_SEARCH_SAMPLES)

        split = _find_lowest_energy_split(
            energies,
            energy_frame_samples,
            search_low,
            search_high,
            target,
        )
        split = max(cursor + 1, min(split, end - 1))
        pieces.append((cursor, split))
        cursor = split
    pieces.append((cursor, end))
    return pieces


def _find_lowest_energy_split(
    energies: NDArray[np.float64],
    frame_samples: int,
    search_low: int,
    search_high: int,
    target: int,
) -> int:
    if energies.size == 0 or search_high < search_low or frame_samples <= 0:
        return target
    first_index = max(0, math.ceil(search_low / frame_samples))
    last_index = min(energies.size - 1, math.floor(search_high / frame_samples))
    if first_index > last_index:
        return target
    window = energies[first_index : last_index + 1]
    median = float(np.median(window))
    minimum = float(np.min(window))
    if median <= 0.0 or minimum >= 0.5 * median:
        return target
    best_index = min(
        range(first_index, last_index + 1),
        key=lambda index: (
            float(energies[index]),
            abs(index * frame_samples - target),
        ),
    )
    return best_index * frame_samples


__all__ = [
    "AudioChunk",
    "build_chunks",
    "normalize_regions",
    "plan_chunks",
]
