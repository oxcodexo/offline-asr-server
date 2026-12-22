from __future__ import annotations

import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from asr_worker_qwen_hf.runtime import (
    GenerationItem,
    LoadedComponents,
    SnapshotInfo,
    TransformersQwenRuntime,
    configure_cuda_memory,
    configure_offline_environment,
    load_transformers_components,
)


class FakeCuda:
    def __init__(self, *, available: bool = True, count: int = 2) -> None:
        self.available = available
        self.count = count
        self.calls: list[tuple[Any, ...]] = []

    def is_available(self) -> bool:
        return self.available

    def device_count(self) -> int:
        return self.count

    def set_device(self, device: int) -> None:
        self.calls.append(("set_device", device))

    def set_per_process_memory_fraction(
        self, fraction: float, device: int
    ) -> None:
        self.calls.append(("set_per_process_memory_fraction", fraction, device))


def snapshot_info(path: Path, *, eos_token_id: int = 2) -> SnapshotInfo:
    path.mkdir(parents=True, exist_ok=True)
    return SnapshotInfo(
        path=path,
        adapter="fihria",
        required_files=(),
        weight_files=(),
        eos_token_id=eos_token_id,
    )


def test_offline_environment_is_forced_on() -> None:
    env = {
        "HF_HUB_OFFLINE": "0",
        "TRANSFORMERS_OFFLINE": "0",
        "HF_HUB_DISABLE_TELEMETRY": "0",
        "DO_NOT_TRACK": "0",
    }

    configure_offline_environment(env)

    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_HUB_DISABLE_TELEMETRY"] == "1"
    assert env["DO_NOT_TRACK"] == "1"
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"


def test_cuda_memory_fraction_is_applied_on_the_assigned_gpu() -> None:
    fake_cuda = FakeCuda()

    configure_cuda_memory(fake_cuda, gpu_id=1, fraction=0.25)

    assert fake_cuda.calls == [
        ("set_device", 1),
        ("set_per_process_memory_fraction", 0.25, 1),
    ]


@pytest.mark.parametrize("fraction", [0.0, -0.1, 1.01])
def test_invalid_memory_fraction_is_rejected_before_cuda_calls(
    fraction: float,
) -> None:
    fake_cuda = FakeCuda()

    with pytest.raises(ValueError):
        configure_cuda_memory(fake_cuda, gpu_id=0, fraction=fraction)

    assert fake_cuda.calls == []


def test_load_transformers_components_sets_eos_and_offline_local_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = snapshot_info(tmp_path / "snapshot", eos_token_id=99)
    fake_cuda = FakeCuda(count=2)
    fake_torch = types.SimpleNamespace(
        bfloat16="torch.bfloat16",
        cuda=fake_cuda,
    )
    processor_calls: list[dict[str, Any]] = []
    model_calls: list[dict[str, Any]] = []
    fake_processor = types.SimpleNamespace(
        tokenizer=types.SimpleNamespace(eos_token_id=2)
    )
    fake_model = types.SimpleNamespace(
        device="cuda:1", dtype="torch.bfloat16"
    )

    class FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> Any:
            processor_calls.append({"path": path, **kwargs})
            return fake_processor

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> Any:
            model_calls.append({"path": path, **kwargs})
            return fake_model

    fake_transformers = types.SimpleNamespace(
        AutoProcessor=FakeAutoProcessor,
        AutoModel=FakeAutoModel,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_asr", types.ModuleType("qwen_asr"))
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    components = load_transformers_components(
        snapshot, gpu_id=1, gpu_memory_utilization=0.35
    )

    assert components.processor is fake_processor
    assert components.model is fake_model
    assert components.eos_token_id == 2
    assert fake_cuda.calls == [
        ("set_device", 1),
        ("set_per_process_memory_fraction", 0.35, 1),
    ]
    assert processor_calls == [
        {"path": str(snapshot.path), "local_files_only": True}
    ]
    assert model_calls == [
        {
            "path": str(snapshot.path),
            "dtype": "torch.bfloat16",
            "device_map": "cuda:1",
            "local_files_only": True,
            "use_safetensors": True,
        }
    ]
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"


def test_load_transformers_components_falls_back_to_snapshot_eos_when_tokenizer_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = snapshot_info(tmp_path / "snapshot", eos_token_id=151645)
    fake_cuda = FakeCuda()
    fake_torch = types.SimpleNamespace(
        bfloat16="torch.bfloat16", cuda=fake_cuda
    )
    fake_processor = types.SimpleNamespace(
        tokenizer=types.SimpleNamespace(eos_token_id=None)
    )
    fake_model = types.SimpleNamespace(device="cuda:0", dtype="torch.bfloat16")

    class FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> Any:
            return fake_processor

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> Any:
            return fake_model

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "qwen_asr", types.ModuleType("qwen_asr"))
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        types.SimpleNamespace(
            AutoProcessor=FakeAutoProcessor, AutoModel=FakeAutoModel
        ),
    )

    components = load_transformers_components(
        snapshot, gpu_id=0, gpu_memory_utilization=0.5
    )

    assert components.eos_token_id == 151645


class FakeTorch:
    def no_grad(self) -> Any:
        return nullcontext()


class FakeTensor:
    def __init__(self, values: list[list[int]]) -> None:
        self.values = values
        self.shape = (len(values), len(values[0]) if values else 0)
        self.to_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def to(self, *args: Any, **kwargs: Any) -> FakeTensor:
        self.to_calls.append((args, kwargs))
        return self

    def __getitem__(self, item: Any) -> FakeTensor:
        assert isinstance(item, tuple) and len(item) == 2
        assert item[0] == slice(None)
        column_slice = item[1]
        assert isinstance(column_slice, slice)
        return FakeTensor(
            [
                row[column_slice]
                for row in self.values
            ]
        )


class FakeBatch(dict[str, Any]):
    def __init__(self, row_count: int = 2) -> None:
        rows = [[1, 2, 3], [4, 5, 6]][:row_count]
        features = [[7, 8], [9, 10]][:row_count]
        super().__init__(
            input_ids=FakeTensor(rows),
            input_features=FakeTensor(features),
        )
        self.device_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def to(self, *args: Any, **kwargs: Any) -> FakeBatch:
        self.device_calls.append((args, kwargs))
        return self


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0


class FakeProcessor:
    def __init__(self) -> None:
        self.tokenizer = FakeTokenizer()
        self.chat_calls: list[tuple[list[dict[str, Any]], dict[str, Any]]] = []
        self.call_kwargs: list[dict[str, Any]] = []
        self.decode_inputs: list[list[list[int]]] = []

    def apply_chat_template(
        self, messages: list[dict[str, Any]], **kwargs: Any
    ) -> str:
        self.chat_calls.append((messages, kwargs))
        return "PROMPT"

    def __call__(self, **kwargs: Any) -> FakeBatch:
        self.call_kwargs.append(kwargs)
        return FakeBatch(row_count=len(kwargs["text"]))

    def batch_decode(
        self, sequences: FakeTensor, **kwargs: Any
    ) -> list[str]:
        self.decode_inputs.append(sequences.values)
        return [f"decoded-{row[0]}" for row in sequences.values]


class FakeGenerated:
    def __init__(self, sequences: FakeTensor) -> None:
        self.sequences = sequences


class FakeModel:
    def __init__(self) -> None:
        self.device = "cuda:1"
        self.dtype = "torch.bfloat16"
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> FakeGenerated:
        self.generate_calls.append(kwargs)
        row_count = len(kwargs["input_ids"].values)
        rows = [
            [1, 2, 3, 101, 102],
            [4, 5, 6, 201, 202],
        ][:row_count]
        return FakeGenerated(FakeTensor(rows))


def test_generation_uses_tokenizer_eos_and_batch_max_new_tokens(
    tmp_path: Path,
) -> None:
    fake_processor = FakeProcessor()
    fake_model = FakeModel()
    components = LoadedComponents(
        torch=FakeTorch(),
        processor=fake_processor,
        model=fake_model,
        eos_token_id=2,
    )
    runtime = TransformersQwenRuntime(loader=lambda *_args, **_kwargs: components)
    runtime.load(
        snapshot_info(tmp_path / "snapshot"),
        gpu_id=1,
        gpu_memory_utilization=0.4,
    )
    audio = np.zeros(8000, dtype=np.float32)

    raw = runtime.generate_batch(
        [
            GenerationItem(audio=audio, max_new_tokens=40),
            GenerationItem(audio=audio, max_new_tokens=77),
        ],
        language="Arabic",
    )

    assert raw == ["decoded-101", "decoded-201"]
    assert len(fake_model.generate_calls) == 1
    generate_call = fake_model.generate_calls[0]
    assert generate_call["max_new_tokens"] == 77
    assert generate_call["eos_token_id"] == 2
    assert "151645" not in str(generate_call)
    assert generate_call["do_sample"] is False
    assert generate_call["input_ids"].shape == (2, 3)
    assert generate_call["input_ids"].to_calls == []
    assert fake_processor.call_kwargs[0]["text"] == [
        "PROMPTlanguage Arabic<asr_text>",
        "PROMPTlanguage Arabic<asr_text>",
    ]
    assert fake_processor.chat_calls[0][1] == {
        "add_generation_prompt": True,
        "tokenize": False,
    }
    assert fake_processor.decode_inputs == [[[101, 102], [201, 202]]]
    assert fake_processor.tokenizer.eos_token_id == 2


def test_generation_without_language_hint_uses_plain_prompt(tmp_path: Path) -> None:
    fake_processor = FakeProcessor()
    fake_processor.tokenizer.eos_token_id = 151645
    fake_model = FakeModel()
    components = LoadedComponents(
        torch=FakeTorch(),
        processor=fake_processor,
        model=fake_model,
        eos_token_id=151645,
    )
    runtime = TransformersQwenRuntime(loader=lambda *_args, **_kwargs: components)
    runtime.load(
        snapshot_info(tmp_path / "snapshot", eos_token_id=151645),
        gpu_id=0,
        gpu_memory_utilization=0.5,
    )

    runtime.generate_batch(
        [GenerationItem(audio=np.zeros(16000, dtype=np.float32), max_new_tokens=32)],
        language=None,
    )

    assert fake_processor.call_kwargs[0]["text"] == ["PROMPT"]
    assert fake_model.generate_calls[0]["eos_token_id"] == 151645


def test_short_audio_is_padded_to_half_a_second_before_processor(
    tmp_path: Path,
) -> None:
    fake_processor = FakeProcessor()
    fake_model = FakeModel()
    components = LoadedComponents(
        torch=FakeTorch(),
        processor=fake_processor,
        model=fake_model,
        eos_token_id=2,
    )
    runtime = TransformersQwenRuntime(loader=lambda *_args, **_kwargs: components)
    runtime.load(
        snapshot_info(tmp_path / "snapshot"),
        gpu_id=0,
        gpu_memory_utilization=0.5,
    )
    short_audio: NDArray[np.float32] = np.zeros(100, dtype=np.float32)

    runtime.generate_batch(
        [GenerationItem(audio=short_audio, max_new_tokens=32)],
        language=None,
    )

    processed_audio = fake_processor.call_kwargs[0]["audio"]
    assert isinstance(processed_audio, list)
    assert len(processed_audio[0]) == 8000
