from __future__ import annotations

import hashlib
from pathlib import Path

from asr_gateway.vad import (
    DEFAULT_MODEL_PATH,
    SileroVoiceActivityDetector,
    SpeechRegion,
    speech_regions_from_probabilities,
)
from tests.support import write_pcm_wav, write_speech_like_wav


def test_bundled_model_provenance_and_license_are_present() -> None:
    assets = DEFAULT_MODEL_PATH.parent
    provenance = (assets / "PROVENANCE.md").read_text(encoding="utf-8")
    license_text = (assets / "LICENSE.silero-vad").read_text(encoding="utf-8")

    assert DEFAULT_MODEL_PATH.is_file()
    digest = hashlib.sha256(DEFAULT_MODEL_PATH.read_bytes()).hexdigest()
    assert digest in provenance
    assert "v6.3" in provenance
    assert "MIT" in license_text
    assert "Silero Team" in license_text


def test_real_vad_returns_no_regions_for_silence(tmp_path: Path) -> None:
    audio = write_pcm_wav(tmp_path / "silence.wav", [0.0] * (16_000 * 3))
    detector = SileroVoiceActivityDetector()

    assert detector.detect(audio) == []


def test_real_vad_detects_generated_speech_regions(tmp_path: Path) -> None:
    audio = write_speech_like_wav(
        tmp_path / "speech.wav",
        duration_seconds=5.0,
        speech_intervals=[(0.5, 1.5), (2.5, 3.5)],
    )
    detector = SileroVoiceActivityDetector()

    regions = detector.detect(audio)

    assert len(regions) == 2
    first, second = regions
    assert 0.4 <= first.start_seconds <= 1.0
    assert 1.4 <= first.end_seconds <= 1.7
    assert 2.4 <= second.start_seconds <= 3.0
    assert 3.4 <= second.end_seconds <= 3.7


def test_probability_state_machine_finds_speech_span() -> None:
    probabilities = [0.0, 0.0, 0.9, 0.9, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]

    regions = speech_regions_from_probabilities(
        probabilities,
        audio_length_samples=len(probabilities) * 512,
        min_speech_duration_ms=0,
        min_silence_duration_ms=0,
        speech_pad_ms=0,
    )

    assert regions == [SpeechRegion(start_sample=1024, end_sample=2560)]


def test_probability_state_machine_filters_short_speech() -> None:
    probabilities = [0.0, 0.0, 0.9, 0.0, 0.0, 0.0]

    regions = speech_regions_from_probabilities(
        probabilities,
        audio_length_samples=len(probabilities) * 512,
        min_speech_duration_ms=250,
        min_silence_duration_ms=0,
        speech_pad_ms=0,
    )

    assert regions == []


def test_probability_state_machine_merges_short_silence() -> None:
    probabilities = [0.9, 0.9, 0.9, 0.9, 0.9, 0.0, 0.9, 0.9, 0.9, 0.9, 0.9]

    regions = speech_regions_from_probabilities(
        probabilities,
        audio_length_samples=len(probabilities) * 512,
        min_speech_duration_ms=0,
        min_silence_duration_ms=100,
        speech_pad_ms=0,
    )

    assert regions == [
        SpeechRegion(start_sample=0, end_sample=len(probabilities) * 512)
    ]


def test_probability_state_machine_pads_and_clamps_regions() -> None:
    probabilities = [0.0, 0.9, 0.9, 0.0]

    regions = speech_regions_from_probabilities(
        probabilities,
        audio_length_samples=len(probabilities) * 512,
        min_speech_duration_ms=0,
        min_silence_duration_ms=0,
        speech_pad_ms=32,
    )

    assert regions == [SpeechRegion(start_sample=0, end_sample=2048)]


def test_threshold_is_configurable() -> None:
    probabilities = [0.6, 0.6, 0.6]

    detected = speech_regions_from_probabilities(
        probabilities,
        audio_length_samples=len(probabilities) * 512,
        threshold=0.5,
        min_speech_duration_ms=0,
        min_silence_duration_ms=0,
        speech_pad_ms=0,
    )
    rejected = speech_regions_from_probabilities(
        probabilities,
        audio_length_samples=len(probabilities) * 512,
        threshold=0.8,
        min_speech_duration_ms=0,
        min_silence_duration_ms=0,
        speech_pad_ms=0,
    )

    assert len(detected) == 1
    assert rejected == []
