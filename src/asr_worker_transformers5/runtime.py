"""Transformers 5 runtime boundary, CUDA reservation, and offline configuration."""

from __future__ import annotations

import os
from collections.abc import MutableMapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from asr_worker_transformers5.parsing import ManifestAdapterOptions
from asr_worker_transformers5.snapshot import (
    ADAPTER_VOXTRAL_REALTIME,
    SnapshotInfo,
)

SAMPLE_RATE = 16_000
WHISPER_ARCHITECTURE = "WhisperForConditionalGeneration"

OFFLINE_ENV: dict[str, str] = {
    "HF_HUB_OFFLINE": "1",
    "TRANSFORMERS_OFFLINE": "1",
    "HF_HUB_DISABLE_TELEMETRY": "1",
    "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
    "DO_NOT_TRACK": "1",
    "HF_DATASETS_OFFLINE": "1",
}


@dataclass(frozen=True)
class GenerationItem:
    audio: NDArray[np.float32]
    max_new_tokens: int


@dataclass(frozen=True)
class LoadedComponents:
    torch: Any
    processor: Any
    model: Any
    adapter: str
    model_task: str
    options: ManifestAdapterOptions
    supports_language_prompt: bool = False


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
        raise ValueError(
            "gpu_memory_utilization must be greater than 0 and at most 1"
        )
    cuda.set_device(gpu_id)
    cuda.set_per_process_memory_fraction(fraction, gpu_id)


def torch_dtype(torch: Any, name: str) -> Any:
    """Resolve a validated manifest dtype name on the loaded torch module."""

    if name == "bfloat16":
        return torch.bfloat16
    if name == "float16":
        return torch.float16
    if name == "float32":
        return torch.float32
    raise ValueError(f"unsupported dtype {name!r}")


def load_transformers_components(
    snapshot: SnapshotInfo,
    *,
    gpu_id: int,
    gpu_memory_utilization: float,
    options: ManifestAdapterOptions | None = None,
) -> LoadedComponents:
    """Load the selected snapshot locally on one GPU with its declared dtype."""

    configure_offline_environment()
    import torch
    from transformers import AutoProcessor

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

    effective_options = options if options is not None else ManifestAdapterOptions()
    snapshot_path = str(snapshot.path)
    trust_local_code = bool(snapshot.trust_local_code)
    processor_kwargs: dict[str, Any] = {
        "local_files_only": True,
        "trust_remote_code": trust_local_code,
    }
    processor = AutoProcessor.from_pretrained(snapshot_path, **processor_kwargs)

    model_kwargs: dict[str, Any] = {
        "device_map": f"cuda:{gpu_id}",
        "local_files_only": True,
        "trust_remote_code": trust_local_code,
        "use_safetensors": True,
    }
    if effective_options.model_attn_implementation is not None:
        model_kwargs["attn_implementation"] = (
            effective_options.model_attn_implementation
        )

    if snapshot.adapter == ADAPTER_VOXTRAL_REALTIME:
        from transformers import VoxtralRealtimeForConditionalGeneration

        model_kwargs["dtype"] = torch.bfloat16
        model = VoxtralRealtimeForConditionalGeneration.from_pretrained(
            snapshot_path, **model_kwargs
        )
        model_task = "voxtral_realtime"
        supports_language_prompt = False
    else:
        if snapshot.model_task == "seq2seq":
            from transformers import AutoModelForSpeechSeq2Seq

            model_kwargs["dtype"] = torch_dtype(torch, effective_options.dtype)
            model = AutoModelForSpeechSeq2Seq.from_pretrained(
                snapshot_path, **model_kwargs
            )
        elif snapshot.model_task == "ctc":
            from transformers import AutoModelForCTC

            model_kwargs["dtype"] = torch_dtype(torch, effective_options.dtype)
            model = AutoModelForCTC.from_pretrained(snapshot_path, **model_kwargs)
        else:
            raise RuntimeError(
                f"unsupported hf-generic model task {snapshot.model_task!r}"
            )
        model_task = snapshot.model_task
        supports_language_prompt = (
            WHISPER_ARCHITECTURE in snapshot.architectures
        )

    return LoadedComponents(
        torch=torch,
        processor=processor,
        model=model,
        adapter=snapshot.adapter,
        model_task=model_task,
        options=effective_options,
        supports_language_prompt=supports_language_prompt,
    )


class Transformers5RuntimeLike(Protocol):
    def load(
        self,
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
        options: ManifestAdapterOptions | None = None,
    ) -> None: ...

    def generate_batch(
        self,
        items: Sequence[GenerationItem],
        *,
        language: str | None,
    ) -> list[str]: ...


class ComponentLoader(Protocol):
    def __call__(
        self,
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
        options: ManifestAdapterOptions | None = None,
    ) -> LoadedComponents: ...


class Transformers5Runtime:
    """Thin Transformers 5 boundary for Voxtral Realtime and generic ASR models."""

    def __init__(self, *, loader: ComponentLoader | None = None) -> None:
        self._loader = loader if loader is not None else load_transformers_components
        self._components: LoadedComponents | None = None

    def load(
        self,
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
        options: ManifestAdapterOptions | None = None,
    ) -> None:
        configure_offline_environment()
        components = self._loader(
            snapshot,
            gpu_id=gpu_id,
            gpu_memory_utilization=gpu_memory_utilization,
            options=options,
        )
        self._components = components

    def generate_batch(
        self,
        items: Sequence[GenerationItem],
        *,
        language: str | None,
    ) -> list[str]:
        if self._components is None:
            raise RuntimeError("runtime is not loaded")
        if not items:
            return []
        for item in items:
            if item.max_new_tokens <= 0:
                raise ValueError("max_new_tokens must be positive")

        components = self._components
        audios: list[NDArray[np.float32]] = []
        for item in items:
            audio = np.asarray(item.audio, dtype=np.float32).reshape(-1)
            if audio.size == 0:
                raise ValueError("audio must not be empty")
            audios.append(audio)
        batch_max_new_tokens = max(item.max_new_tokens for item in items)

        if components.adapter == ADAPTER_VOXTRAL_REALTIME:
            return self._generate_voxtral(
                components,
                audios,
                max_new_tokens=batch_max_new_tokens,
            )
        if components.model_task == "ctc":
            return self._generate_ctc(components, audios)
        return self._generate_seq2seq(
            components,
            audios,
            max_new_tokens=batch_max_new_tokens,
            language=language,
        )

    @staticmethod
    def _move_inputs(inputs: Any, model: Any) -> Any:
        if hasattr(inputs, "to"):
            return inputs.to(model.device, dtype=model.dtype)
        return inputs

    def _generate_voxtral(
        self,
        components: LoadedComponents,
        audios: list[NDArray[np.float32]],
        *,
        max_new_tokens: int,
    ) -> list[str]:
        processor = components.processor
        model = components.model
        inputs = processor(audios, return_tensors="pt")
        inputs = self._move_inputs(inputs, model)
        with components.torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
            )
        decoded = processor.batch_decode(outputs, skip_special_tokens=True)
        return [str(value) for value in decoded]

    def _generate_seq2seq(
        self,
        components: LoadedComponents,
        audios: list[NDArray[np.float32]],
        *,
        max_new_tokens: int,
        language: str | None,
    ) -> list[str]:
        processor = components.processor
        model = components.model
        options = components.options
        is_whisper = components.supports_language_prompt
        padding: bool | str = "max_length" if is_whisper else options.processor_padding
        inputs = processor(
            audio=audios,
            sampling_rate=options.processor_sampling_rate,
            return_tensors="pt",
            padding=padding,
        )
        inputs = self._move_inputs(inputs, model)
        generate_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": False,
        }
        if (
            is_whisper
            and options.language_mode == "prompt"
            and language is not None
        ):
            generate_kwargs["language"] = language
        with components.torch.no_grad():
            outputs = model.generate(**inputs, **generate_kwargs)
        decoded = processor.batch_decode(outputs, skip_special_tokens=True)
        return [str(value) for value in decoded]

    def _generate_ctc(
        self,
        components: LoadedComponents,
        audios: list[NDArray[np.float32]],
    ) -> list[str]:
        processor = components.processor
        model = components.model
        options = components.options
        inputs = processor(
            audio=audios,
            sampling_rate=options.processor_sampling_rate,
            return_tensors="pt",
            padding=options.processor_padding,
        )
        inputs = self._move_inputs(inputs, model)
        with components.torch.no_grad():
            logits = model(**inputs).logits
            predicted_ids = components.torch.argmax(logits, dim=-1)
        decoded = processor.batch_decode(predicted_ids, skip_special_tokens=True)
        return [str(value) for value in decoded]


__all__ = [
    "ComponentLoader",
    "GenerationItem",
    "LoadedComponents",
    "OFFLINE_ENV",
    "SAMPLE_RATE",
    "Transformers5Runtime",
    "Transformers5RuntimeLike",
    "configure_cuda_memory",
    "configure_offline_environment",
    "load_transformers_components",
    "torch_dtype",
]
