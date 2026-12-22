"""Qwen3-ASR Transformers runtime boundary and CUDA/offline configuration."""

from __future__ import annotations

import os
from collections.abc import MutableMapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from asr_worker_qwen_hf.snapshot import SnapshotInfo

SAMPLE_RATE = 16_000
MIN_ASR_AUDIO_SECONDS = 0.5
MIN_ASR_AUDIO_SAMPLES = int(SAMPLE_RATE * MIN_ASR_AUDIO_SECONDS)

OFFLINE_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
    "HF_DATASETS_OFFLINE": "1",
}

EosTokenIds = int | list[int]


@dataclass(frozen=True)
class GenerationItem:
    audio: NDArray[np.float32]
    max_new_tokens: int


class QwenRuntime(Protocol):
    def load(
        self,
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
    ) -> None: ...

    def generate_batch(
        self,
        items: list[GenerationItem] | tuple[GenerationItem, ...],
        *,
        language: str | None,
    ) -> list[str]: ...


@dataclass(frozen=True)
class LoadedComponents:
    torch: Any
    processor: Any
    model: Any
    eos_token_id: EosTokenIds


def configure_offline_environment(
    env: MutableMapping[str, str] | None = None,
) -> None:
    """Force Hugging Face and telemetry-disabling offline settings."""

    target = os.environ if env is None else env
    for key, value in OFFLINE_ENV.items():
        target[key] = value


def configure_cuda_memory(
    cuda: Any, *, gpu_id: int, fraction: float
) -> None:
    """Select the assigned GPU and apply its per-process memory fraction."""

    if gpu_id < 0:
        raise ValueError("gpu_id must not be negative")
    if not 0 < fraction <= 1:
        raise ValueError("gpu_memory_utilization must be greater than 0 and at most 1")
    cuda.set_device(gpu_id)
    cuda.set_per_process_memory_fraction(fraction, gpu_id)


def tokenizer_eos_token_id(
    tokenizer: Any, *, fallback: EosTokenIds
) -> EosTokenIds:
    """Use the loaded tokenizer's own EOS token id, never a hardcoded Qwen2 id."""

    candidate = getattr(tokenizer, "eos_token_id", None)
    if isinstance(candidate, bool):
        return fallback
    if isinstance(candidate, int):
        return candidate if candidate >= 0 else fallback
    if isinstance(candidate, list) and candidate:
        valid = [
            item
            for item in candidate
            if isinstance(item, int) and not isinstance(item, bool) and item >= 0
        ]
        if valid:
            return valid
    return fallback


def build_prompt(processor: Any, language: str | None) -> str:
    """Build the canonical audio-only Qwen3-ASR prompt with optional force prefix."""

    messages = [
        {"role": "system", "content": ""},
        {"role": "user", "content": [{"type": "audio", "audio": ""}]},
    ]
    prompt = str(
        processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
        )
    )
    if language:
        prompt = f"{prompt}language {language}<asr_text>"
    return prompt


def load_transformers_components(
    snapshot: SnapshotInfo,
    *,
    gpu_id: int,
    gpu_memory_utilization: float,
) -> LoadedComponents:
    """Load the qwen-asr architecture and snapshot in BF16 locally on one GPU."""

    configure_offline_environment()
    import qwen_asr  # noqa: F401  registers the qwen3_asr architecture
    import torch
    from transformers import AutoModel, AutoProcessor

    if not bool(torch.cuda.is_available()):
        raise RuntimeError("CUDA is not available in the worker container")
    device_count = int(torch.cuda.device_count())
    if gpu_id < 0 or gpu_id >= device_count:
        raise RuntimeError(
            f"requested GPU {gpu_id} is not available "
            f"(visible CUDA devices: {device_count})"
        )
    configure_cuda_memory(
        torch.cuda,
        gpu_id=gpu_id,
        fraction=gpu_memory_utilization,
    )

    processor = AutoProcessor.from_pretrained(
        str(snapshot.path), local_files_only=True
    )
    model = AutoModel.from_pretrained(
        str(snapshot.path),
        dtype=torch.bfloat16,
        device_map=f"cuda:{gpu_id}",
        local_files_only=True,
        use_safetensors=True,
    )
    eos_token_id = tokenizer_eos_token_id(
        processor.tokenizer, fallback=snapshot.eos_token_id
    )
    return LoadedComponents(
        torch=torch,
        processor=processor,
        model=model,
        eos_token_id=eos_token_id,
    )


class ComponentLoader(Protocol):
    def __call__(
        self,
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
    ) -> LoadedComponents: ...


class TransformersQwenRuntime:
    """Thin Transformers-backend boundary used by both qwen-hf adapters."""

    def __init__(self, *, loader: ComponentLoader | None = None) -> None:
        self._loader = loader if loader is not None else load_transformers_components
        self._components: LoadedComponents | None = None
        self._eos_token_id: EosTokenIds | None = None

    @property
    def eos_token_id(self) -> EosTokenIds:
        if self._eos_token_id is None:
            raise RuntimeError("runtime is not loaded")
        return self._eos_token_id

    def load(
        self,
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
    ) -> None:
        configure_offline_environment()
        components = self._loader(
            snapshot,
            gpu_id=gpu_id,
            gpu_memory_utilization=gpu_memory_utilization,
        )
        eos_token_id = tokenizer_eos_token_id(
            components.processor.tokenizer,
            fallback=components.eos_token_id,
        )
        self._components = components
        self._eos_token_id = eos_token_id

    def generate_batch(
        self,
        items: Sequence[GenerationItem],
        *,
        language: str | None,
    ) -> list[str]:
        if self._components is None or self._eos_token_id is None:
            raise RuntimeError("runtime is not loaded")
        if not items:
            return []
        for item in items:
            if item.max_new_tokens <= 0:
                raise ValueError("max_new_tokens must be positive")

        components = self._components
        processor = components.processor
        model = components.model
        prompt = build_prompt(processor, language)
        texts = [prompt for _ in items]
        audios: list[NDArray[np.float32]] = []
        for item in items:
            audio = np.asarray(item.audio, dtype=np.float32)
            if audio.ndim != 1:
                audio = audio.reshape(-1)
            if audio.shape[0] < MIN_ASR_AUDIO_SAMPLES:
                audio = np.pad(
                    audio,
                    (0, MIN_ASR_AUDIO_SAMPLES - audio.shape[0]),
                    mode="constant",
                )
            audios.append(audio)

        inputs = processor(
            text=texts,
            audio=audios,
            return_tensors="pt",
            padding=True,
        )
        inputs = inputs.to(model.device).to(model.dtype)
        batch_max_new_tokens = max(item.max_new_tokens for item in items)
        no_grad = getattr(components.torch, "no_grad", None)
        context = no_grad() if callable(no_grad) else nullcontext()
        with context:
            generated = model.generate(
                **inputs,
                max_new_tokens=batch_max_new_tokens,
                do_sample=False,
                eos_token_id=self._eos_token_id,
            )
        sequences = getattr(generated, "sequences", generated)
        prompt_length = int(inputs["input_ids"].shape[1])
        new_tokens = sequences[:, prompt_length:]
        decoded = processor.batch_decode(
            new_tokens,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
        results = [str(value) for value in decoded]
        if len(results) != len(items):
            raise RuntimeError(
                "runtime returned a mismatched number of decoded outputs"
            )
        return results


__all__ = [
    "OFFLINE_ENV",
    "EosTokenIds",
    "GenerationItem",
    "LoadedComponents",
    "QwenRuntime",
    "SnapshotInfo",
    "TransformersQwenRuntime",
    "build_prompt",
    "configure_cuda_memory",
    "configure_offline_environment",
    "load_transformers_components",
    "tokenizer_eos_token_id",
]
