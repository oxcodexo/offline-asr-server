"""CPU-only Silero VAD ONNX speech region detection.

The model is bundled at ``asr_gateway/assets/silero_vad.onnx`` (Silero VAD v6.3,
MIT license; see ``assets/PROVENANCE.md`` and ``assets/LICENSE.silero-vad``).
The post-processing state machine is adapted from Silero's MIT-licensed
``get_speech_timestamps_from_probs`` implementation, without any Torch
dependency.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import onnxruntime as ort

from asr_gateway.wav_io import inspect_wav, iter_wav_frames, validate_normalized_wav

SAMPLE_RATE = 16_000
FRAME_SAMPLES = 512
CONTEXT_SAMPLES = 64
STATE_SHAPE = (2, 1, 128)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "assets" / "silero_vad.onnx"

DEFAULT_THRESHOLD = 0.5
DEFAULT_MIN_SPEECH_DURATION_MS = 250
DEFAULT_MIN_SILENCE_DURATION_MS = 100
DEFAULT_SPEECH_PAD_MS = 30

_SESSION_CACHE: dict[Path, ort.InferenceSession] = {}
_SESSION_LOCK = threading.Lock()


class VadError(Exception):
    """The VAD model could not be loaded or run."""


@dataclass(frozen=True)
class SpeechRegion:
    """A speech span in samples of the normalized 16 kHz audio."""

    start_sample: int
    end_sample: int

    @property
    def start_seconds(self) -> float:
        return self.start_sample / SAMPLE_RATE

    @property
    def end_seconds(self) -> float:
        return self.end_sample / SAMPLE_RATE


class VoiceActivityDetector(Protocol):
    def detect(self, audio_path: Path) -> list[SpeechRegion]: ...


@dataclass(frozen=True)
class VadParameters:
    threshold: float = DEFAULT_THRESHOLD
    min_speech_duration_ms: int = DEFAULT_MIN_SPEECH_DURATION_MS
    min_silence_duration_ms: int = DEFAULT_MIN_SILENCE_DURATION_MS
    speech_pad_ms: int = DEFAULT_SPEECH_PAD_MS


def _load_session(model_path: Path) -> ort.InferenceSession:
    resolved = model_path.resolve()
    with _SESSION_LOCK:
        cached = _SESSION_CACHE.get(resolved)
        if cached is not None:
            return cached
        if not resolved.is_file():
            raise VadError(f"VAD model file not found: {resolved}")
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        try:
            session = ort.InferenceSession(
                str(resolved),
                sess_options=options,
                providers=["CPUExecutionProvider"],
            )
        except Exception as exc:  # onnxruntime raises several error types
            raise VadError(f"could not load VAD model {resolved}: {exc}") from exc
        _SESSION_CACHE[resolved] = session
        return session


class SileroVoiceActivityDetector:
    """Runs the bundled Silero VAD ONNX model on CPU over 16 kHz mono WAV."""

    def __init__(
        self,
        model_path: Path | None = None,
        *,
        parameters: VadParameters | None = None,
    ) -> None:
        self._model_path = model_path or DEFAULT_MODEL_PATH
        self._parameters = parameters or VadParameters()
        self._session = _load_session(self._model_path)

    def detect(self, audio_path: Path) -> list[SpeechRegion]:
        info = inspect_wav(audio_path)
        validate_normalized_wav(info)
        probabilities = self._probabilities(audio_path)
        return speech_regions_from_probabilities(
            probabilities,
            audio_length_samples=info.frames,
            threshold=self._parameters.threshold,
            min_speech_duration_ms=self._parameters.min_speech_duration_ms,
            min_silence_duration_ms=self._parameters.min_silence_duration_ms,
            speech_pad_ms=self._parameters.speech_pad_ms,
        )

    def _probabilities(self, audio_path: Path) -> list[float]:
        state = np.zeros(STATE_SHAPE, dtype=np.float32)
        context = np.zeros(CONTEXT_SAMPLES, dtype=np.float32)
        sample_rate = np.array(SAMPLE_RATE, dtype=np.int64)
        probabilities: list[float] = []
        try:
            for frame in iter_wav_frames(audio_path, FRAME_SAMPLES):
                input_tensor = np.concatenate((context, frame))[None, :]
                outputs: list[Any] = self._session.run(
                    None,
                    {"input": input_tensor, "state": state, "sr": sample_rate},
                )
                output = np.asarray(outputs[0]).reshape(-1)
                probabilities.append(float(output[0]))
                state = np.asarray(outputs[1], dtype=np.float32)
                context = input_tensor[0, -CONTEXT_SAMPLES:].copy()
        except Exception as exc:
            raise VadError(f"VAD inference failed for {audio_path}: {exc}") from exc
        return probabilities


def speech_regions_from_probabilities(
    probabilities: Sequence[float],
    *,
    audio_length_samples: int,
    threshold: float = DEFAULT_THRESHOLD,
    min_speech_duration_ms: int = DEFAULT_MIN_SPEECH_DURATION_MS,
    min_silence_duration_ms: int = DEFAULT_MIN_SILENCE_DURATION_MS,
    speech_pad_ms: int = DEFAULT_SPEECH_PAD_MS,
    sample_rate: int = SAMPLE_RATE,
) -> list[SpeechRegion]:
    """Convert per-frame speech probabilities into padded speech regions."""

    window_samples = FRAME_SAMPLES if sample_rate == SAMPLE_RATE else 256
    min_speech_samples = sample_rate * min_speech_duration_ms / 1000
    speech_pad_samples = sample_rate * speech_pad_ms / 1000
    min_silence_samples = sample_rate * min_silence_duration_ms / 1000
    neg_threshold = max(threshold - 0.15, 0.01)

    triggered = False
    speeches: list[dict[str, int]] = []
    current: dict[str, int] = {}
    temp_end = 0

    for index, probability in enumerate(probabilities):
        current_sample = window_samples * index
        if probability >= threshold and temp_end:
            temp_end = 0
        if probability >= threshold and not triggered:
            triggered = True
            current = {"start": current_sample}
            continue
        if probability < neg_threshold and triggered:
            if not temp_end:
                temp_end = current_sample
            silence_duration = current_sample - temp_end
            if silence_duration < min_silence_samples:
                continue
            current["end"] = temp_end
            if current["end"] - current["start"] > min_speech_samples:
                speeches.append(current)
            current = {}
            temp_end = 0
            triggered = False
            continue

    if current and (audio_length_samples - current["start"]) > min_speech_samples:
        current["end"] = audio_length_samples
        speeches.append(current)

    for index, speech in enumerate(speeches):
        if index == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if index != len(speeches) - 1:
            silence_duration = speeches[index + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                half_silence = int(silence_duration // 2)
                speech["end"] += half_silence
                speeches[index + 1]["start"] = int(
                    max(0, speeches[index + 1]["start"] - half_silence)
                )
            else:
                speech["end"] = int(
                    min(audio_length_samples, speech["end"] + speech_pad_samples)
                )
                speeches[index + 1]["start"] = int(
                    max(0, speeches[index + 1]["start"] - speech_pad_samples)
                )
        else:
            speech["end"] = int(
                min(audio_length_samples, speech["end"] + speech_pad_samples)
            )

    regions: list[SpeechRegion] = []
    for speech in speeches:
        start = max(0, speech["start"])
        end = min(audio_length_samples, speech["end"])
        if end > start:
            regions.append(SpeechRegion(start_sample=start, end_sample=end))
    return regions
