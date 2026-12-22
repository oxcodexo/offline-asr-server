from __future__ import annotations

import math
import wave
from pathlib import Path

from asr_gateway.chunking import AudioChunk, build_chunks, plan_chunks
from asr_gateway.vad import SAMPLE_RATE, SileroVoiceActivityDetector, SpeechRegion
from asr_gateway.wav_io import inspect_wav
from tests.support import (
    RegionListDetector,
    write_pcm_wav,
    write_speech_like_wav,
)


def assert_speech_covered(
    chunks: list[AudioChunk], regions: list[SpeechRegion]
) -> None:
    ordered = sorted(chunks, key=lambda chunk: chunk.start_sample)
    for region in regions:
        cursor = region.start_sample
        for chunk in ordered:
            if chunk.end_sample <= cursor:
                continue
            if chunk.start_sample > cursor:
                break
            cursor = max(cursor, chunk.end_sample)
            if cursor >= region.end_sample:
                break
        assert cursor >= region.end_sample, (
            f"speech region {region} is not covered by chunks {chunks}"
        )


def test_multi_speech_with_silence_groups_at_silence_boundaries(
    tmp_path: Path,
) -> None:
    audio = write_speech_like_wav(
        tmp_path / "multi.wav",
        duration_seconds=8.0,
        speech_intervals=[(0.5, 1.5), (2.0, 3.0), (4.5, 5.5)],
    )
    detector = RegionListDetector([(0.5, 1.5), (2.0, 3.0), (4.5, 5.5)])

    chunks = build_chunks(
        audio,
        tmp_path / "chunks",
        detector,
        chunk_max_seconds=3.0,
    )

    assert [(chunk.start_sample, chunk.end_sample) for chunk in chunks] == [
        (8_000, 48_000),
        (72_000, 88_000),
    ]
    assert [chunk.id for chunk in chunks] == ["chunk-000", "chunk-001"]
    assert [chunk.start for chunk in chunks] == [0.5, 4.5]
    assert [chunk.end for chunk in chunks] == [3.0, 5.5]
    for chunk in chunks:
        assert chunk.end - chunk.start <= 3.0
        info = inspect_wav(chunk.path)
        assert info.sample_rate == 16_000
        assert info.channels == 1
        assert info.frames == chunk.end_sample - chunk.start_sample
        assert chunk.path.parent == tmp_path / "chunks"
        with wave.open(str(audio), "rb") as source, wave.open(
            str(chunk.path), "rb"
        ) as chunk_file:
            source.setpos(chunk.start_sample)
            expected = source.readframes(chunk.end_sample - chunk.start_sample)
            actual = chunk_file.readframes(chunk.end_sample - chunk.start_sample)
        assert actual == expected
    assert_speech_covered(
        chunks,
        [
            SpeechRegion(8_000, 24_000),
            SpeechRegion(32_000, 48_000),
            SpeechRegion(72_000, 88_000),
        ],
    )
    # The split between chunk-000 and chunk-001 lands inside the silence gap.
    assert chunks[0].end <= 4.5
    assert chunks[1].start >= 3.0


def test_long_continuous_speech_is_split_under_cap_with_full_coverage(
    tmp_path: Path,
) -> None:
    total_samples = SAMPLE_RATE * 7
    tone = [
        0.5 * math.sin(2 * math.pi * 440 * index / SAMPLE_RATE)
        for index in range(total_samples)
    ]
    audio = write_pcm_wav(tmp_path / "long.wav", tone)
    detector = RegionListDetector([(0.0, 7.0)])

    chunks = build_chunks(
        audio,
        tmp_path / "chunks",
        detector,
        chunk_max_seconds=3.0,
    )

    assert [(chunk.start_sample, chunk.end_sample) for chunk in chunks] == [
        (0, 48_000),
        (48_000, 80_000),
        (80_000, 112_000),
    ]
    assert [chunk.start for chunk in chunks] == [0.0, 3.0, 5.0]
    assert [chunk.end for chunk in chunks] == [3.0, 5.0, 7.0]
    assert all(chunk.end - chunk.start <= 3.0 for chunk in chunks)
    assert chunks[0].start_sample == 0
    assert chunks[-1].end_sample == total_samples
    for previous, following in zip(chunks, chunks[1:], strict=False):
        assert previous.end_sample == following.start_sample
    assert_speech_covered(chunks, [SpeechRegion(0, total_samples)])


def test_mid_speech_split_prefers_lowest_energy_dip(tmp_path: Path) -> None:
    total_samples = int(SAMPLE_RATE * 5.5)
    dip_start = int(SAMPLE_RATE * 2.56)
    dip_end = int(SAMPLE_RATE * 2.64)
    samples = [
        0.0
        if dip_start <= index < dip_end
        else 0.5 * math.sin(2 * math.pi * 440 * index / SAMPLE_RATE)
        for index in range(total_samples)
    ]
    audio = write_pcm_wav(tmp_path / "dip.wav", samples)
    detector = RegionListDetector([(0.0, 5.5)])

    chunks = build_chunks(
        audio,
        tmp_path / "chunks",
        detector,
        chunk_max_seconds=3.0,
    )

    assert len(chunks) == 2
    split_sample = chunks[0].end_sample
    assert chunks[1].start_sample == split_sample
    assert dip_start <= split_sample <= dip_end
    assert split_sample != round(SAMPLE_RATE * 2.75)
    assert chunks[0].end - chunks[0].start <= 3.0
    assert chunks[1].end - chunks[1].start <= 3.0
    assert chunks[0].start_sample == 0
    assert chunks[-1].end_sample == total_samples


def test_short_clip_produces_one_exact_chunk(tmp_path: Path) -> None:
    audio = write_speech_like_wav(
        tmp_path / "short.wav",
        duration_seconds=0.8,
        speech_intervals=[(0.0, 0.8)],
    )
    detector = RegionListDetector([(0.0, 0.8)])

    chunks = build_chunks(
        audio,
        tmp_path / "chunks",
        detector,
        chunk_max_seconds=30.0,
    )

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.id == "chunk-000"
    assert chunk.start_sample == 0
    assert chunk.end_sample == int(SAMPLE_RATE * 0.8)
    assert chunk.start == 0.0
    assert chunk.end == 0.8
    assert inspect_wav(chunk.path).frames == int(SAMPLE_RATE * 0.8)


def test_silence_only_produces_no_chunks(tmp_path: Path) -> None:
    audio = write_pcm_wav(tmp_path / "silence.wav", [0.0] * (SAMPLE_RATE * 2))
    detector = RegionListDetector([])

    chunks = build_chunks(
        audio,
        tmp_path / "chunks",
        detector,
        chunk_max_seconds=30.0,
    )

    assert chunks == []
    assert not (tmp_path / "chunks").exists()


def test_real_vad_generated_speech_groups_and_splits_at_silence_boundaries(
    tmp_path: Path,
) -> None:
    audio = write_speech_like_wav(
        tmp_path / "speech-like.wav",
        duration_seconds=5.0,
        speech_intervals=[(0.5, 1.5), (2.5, 3.5)],
    )
    detector = SileroVoiceActivityDetector()
    regions = detector.detect(audio)
    assert len(regions) == 2

    grouped = build_chunks(
        audio,
        tmp_path / "chunks-grouped",
        detector,
        chunk_max_seconds=3.0,
    )
    assert len(grouped) == 1
    assert grouped[0].start_sample == regions[0].start_sample
    assert grouped[0].end_sample == regions[1].end_sample
    assert grouped[0].end - grouped[0].start <= 3.0
    assert grouped[0].end < 4.0  # trailing silence is excluded
    assert_speech_covered(grouped, regions)

    split = build_chunks(
        audio,
        tmp_path / "chunks-split",
        detector,
        chunk_max_seconds=2.0,
    )
    assert len(split) == 2
    assert [(chunk.start_sample, chunk.end_sample) for chunk in split] == [
        (region.start_sample, region.end_sample) for region in regions
    ]
    assert all(chunk.end - chunk.start <= 2.0 for chunk in split)
    assert_speech_covered(split, regions)


def test_plan_chunks_never_exceeds_cap_for_many_lengths() -> None:
    for total_seconds in (0.5, 2.0, 3.0, 5.5, 7.0, 12.0, 31.0, 61.0):
        total_samples = round(total_seconds * SAMPLE_RATE)
        spans = plan_chunks(
            [SpeechRegion(0, total_samples)],
            total_samples=total_samples,
            sample_rate=SAMPLE_RATE,
            chunk_max_seconds=3.0,
        )
        assert spans[0][0] == 0
        assert spans[-1][1] == total_samples
        for start, end in spans:
            assert 0 < end - start <= 3.0 * SAMPLE_RATE
        for previous, following in zip(spans, spans[1:], strict=False):
            assert previous[1] == following[0]


def test_plan_chunks_respects_default_30_second_cap() -> None:
    total_samples = SAMPLE_RATE * 61
    spans = plan_chunks(
        [SpeechRegion(0, total_samples)],
        total_samples=total_samples,
        sample_rate=SAMPLE_RATE,
        chunk_max_seconds=30.0,
    )

    assert spans == [
        (0, SAMPLE_RATE * 30),
        (SAMPLE_RATE * 30, SAMPLE_RATE * 30 + SAMPLE_RATE * 31 // 2),
        (SAMPLE_RATE * 30 + SAMPLE_RATE * 31 // 2, total_samples),
    ]
    assert all(0 < end - start <= SAMPLE_RATE * 30 for start, end in spans)
