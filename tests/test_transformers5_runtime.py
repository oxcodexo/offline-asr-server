from __future__ import annotations

import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from asr_worker_transformers5.parsing import ManifestAdapterOptions
from asr_worker_transformers5.runtime import (
    OFFLINE_ENV,
    GenerationItem,
    LoadedComponents,
    Transformers5Runtime,
    configure_cuda_memory,
    configure_offline_environment,
    load_transformers_components,
    torch_dtype,
)
from asr_worker_transformers5.snapshot import SnapshotInfo, validate_snapshot
from tests.transformers5_support import (
    write_generic_snapshot,
    write_voxtral_snapshot,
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


class FakeTorch:
    bfloat16 = "torch.bfloat16"
    float16 = "torch.float16"
    float32 = "torch.float32"

    def __init__(self) -> None:
        self.cuda = FakeCuda()

    def no_grad(self) -> Any:
        return nullcontext()

    def argmax(self, values: Any, dim: int) -> tuple[str, Any, int]:
        return ("argmax", values, dim)


def voxtral_snapshot(tmp_path: Path) -> SnapshotInfo:
    return validate_snapshot(
        write_voxtral_snapshot(tmp_path / "voxtral"),
        adapter="voxtral-realtime",
    )


def generic_snapshot(
    tmp_path: Path,
    *,
    architecture: str = "WhisperForConditionalGeneration",
    options: ManifestAdapterOptions | None = None,
) -> SnapshotInfo:
    return validate_snapshot(
        write_generic_snapshot(tmp_path / "generic", architecture=architecture),
        adapter="hf-generic",
        options=options,
    )


def test_offline_environment_is_forced_on() -> None:
    env = {key: "0" for key in OFFLINE_ENV}

    configure_offline_environment(env)

    assert env == OFFLINE_ENV
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["TRANSFORMERS_OFFLINE"] == "1"
    assert env["HF_HUB_DISABLE_IMPLICIT_TOKEN"] == "1"


def test_cuda_memory_fraction_is_applied_on_the_assigned_gpu() -> None:
    fake_cuda = FakeCuda()

    configure_cuda_memory(fake_cuda, gpu_id=1, fraction=0.25)

    assert fake_cuda.calls == [
        ("set_device", 1),
        ("set_per_process_memory_fraction", 0.25, 1),
    ]


@pytest.mark.parametrize(
    ("gpu_id", "fraction"),
    [(-1, 0.5), (0, 0.0), (0, -0.1), (0, 1.01)],
)
def test_invalid_cuda_settings_are_rejected_before_calls(
    gpu_id: int, fraction: float
) -> None:
    fake_cuda = FakeCuda()

    with pytest.raises(ValueError):
        configure_cuda_memory(fake_cuda, gpu_id=gpu_id, fraction=fraction)

    assert fake_cuda.calls == []


def test_torch_dtype_resolves_manifest_names_and_rejects_unknown() -> None:
    fake_torch = FakeTorch()
    assert torch_dtype(fake_torch, "bfloat16") == "torch.bfloat16"
    assert torch_dtype(fake_torch, "float16") == "torch.float16"
    assert torch_dtype(fake_torch, "float32") == "torch.float32"
    with pytest.raises(ValueError, match="unsupported dtype"):
        torch_dtype(fake_torch, "int8")


def install_load_fakes(
    monkeypatch: pytest.MonkeyPatch,
    *,
    cuda_available: bool = True,
    cuda_count: int = 2,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    fake_cuda = FakeCuda(available=cuda_available, count=cuda_count)
    fake_torch = types.SimpleNamespace(
        cuda=fake_cuda,
        bfloat16="torch.bfloat16",
        float16="torch.float16",
        float32="torch.float32",
    )
    processor_calls: list[dict[str, Any]] = []
    model_calls: list[dict[str, Any]] = []
    fake_processor = types.SimpleNamespace(name="processor")
    fake_model = types.SimpleNamespace(name="model")

    class FakeAutoProcessor:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> Any:
            processor_calls.append({"path": path, **kwargs})
            return fake_processor

    class FakeModelClass:
        @classmethod
        def from_pretrained(cls, path: str, **kwargs: Any) -> Any:
            model_calls.append({"path": path, **kwargs})
            return fake_model

    fake_transformers = types.SimpleNamespace(
        AutoProcessor=FakeAutoProcessor,
        AutoModelForSpeechSeq2Seq=FakeModelClass,
        AutoModelForCTC=FakeModelClass,
        VoxtralRealtimeForConditionalGeneration=FakeModelClass,
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    return (
        processor_calls,
        model_calls,
        {
            "cuda": fake_cuda,
            "processor": fake_processor,
            "model": fake_model,
        },
    )


def test_load_voxtral_components_is_offline_bf16_and_on_assigned_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = voxtral_snapshot(tmp_path)
    processor_calls, model_calls, fakes = install_load_fakes(
        monkeypatch, cuda_count=2
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")
    options = ManifestAdapterOptions(batch_size=2)

    components = load_transformers_components(
        snapshot,
        gpu_id=1,
        gpu_memory_utilization=0.35,
        options=options,
    )

    assert components.torch is sys.modules["torch"]
    assert components.processor is fakes["processor"]
    assert components.model is fakes["model"]
    assert components.adapter == "voxtral-realtime"
    assert components.model_task == "voxtral_realtime"
    assert components.options == options
    assert components.supports_language_prompt is False
    assert fakes["cuda"].calls == [
        ("set_device", 1),
        ("set_per_process_memory_fraction", 0.35, 1),
    ]
    assert processor_calls == [
        {
            "path": str(snapshot.path),
            "local_files_only": True,
            "trust_remote_code": False,
        }
    ]
    assert model_calls == [
        {
            "path": str(snapshot.path),
            "device_map": "cuda:1",
            "local_files_only": True,
            "trust_remote_code": False,
            "use_safetensors": True,
            "dtype": "torch.bfloat16",
        }
    ]
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"


def test_load_generic_seq2seq_applies_dtype_attn_and_local_code_opt_in(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = ManifestAdapterOptions(
        dtype="float16",
        model_attn_implementation="sdpa",
        trust_local_code=True,
    )
    snapshot = generic_snapshot(tmp_path, options=options)
    processor_calls, model_calls, _ = install_load_fakes(monkeypatch)

    components = load_transformers_components(
        snapshot,
        gpu_id=0,
        gpu_memory_utilization=0.5,
        options=options,
    )

    assert components.adapter == "hf-generic"
    assert components.model_task == "seq2seq"
    assert components.supports_language_prompt is True
    assert processor_calls == [
        {
            "path": str(snapshot.path),
            "local_files_only": True,
            "trust_remote_code": True,
        }
    ]
    assert model_calls == [
        {
            "path": str(snapshot.path),
            "device_map": "cuda:0",
            "local_files_only": True,
            "trust_remote_code": True,
            "use_safetensors": True,
            "dtype": "torch.float16",
            "attn_implementation": "sdpa",
        }
    ]


def test_load_generic_ctc_uses_auto_model_for_ctc(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    options = ManifestAdapterOptions(dtype="float32")
    snapshot = generic_snapshot(
        tmp_path,
        architecture="Wav2Vec2ForCTC",
        options=options,
    )
    processor_calls, model_calls, _ = install_load_fakes(monkeypatch)

    components = load_transformers_components(
        snapshot,
        gpu_id=0,
        gpu_memory_utilization=0.9,
        options=options,
    )

    assert components.model_task == "ctc"
    assert components.supports_language_prompt is False
    assert processor_calls[0]["trust_remote_code"] is False
    assert model_calls[0]["dtype"] == "torch.float32"
    assert "attn_implementation" not in model_calls[0]


def test_load_rejects_unavailable_cuda_and_out_of_range_gpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = voxtral_snapshot(tmp_path)

    install_load_fakes(monkeypatch, cuda_available=False)
    with pytest.raises(RuntimeError, match="CUDA is not available"):
        load_transformers_components(
            snapshot, gpu_id=0, gpu_memory_utilization=0.5
        )

    install_load_fakes(monkeypatch, cuda_count=1)
    with pytest.raises(RuntimeError, match="requested GPU 1 is not available"):
        load_transformers_components(
            snapshot, gpu_id=1, gpu_memory_utilization=0.5
        )


class FakeBatch(dict[str, Any]):
    def __init__(self, **values: Any) -> None:
        super().__init__(**values)
        self.to_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def to(self, *args: Any, **kwargs: Any) -> FakeBatch:
        self.to_calls.append((args, kwargs))
        return self


class FakeProcessor:
    def __init__(self, *, outputs: list[str] | None = None) -> None:
        self.call_args: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
        self.decode_calls: list[tuple[Any, dict[str, Any]]] = []
        self.outputs = outputs or [" one ", "two"]
        self.batch = FakeBatch(input_ids="ids", attention_mask="mask")

    def __call__(self, *args: Any, **kwargs: Any) -> FakeBatch:
        self.call_args.append((args, kwargs))
        return self.batch

    def batch_decode(self, outputs: Any, **kwargs: Any) -> list[str]:
        self.decode_calls.append((outputs, kwargs))
        return self.outputs


class FakeGenerateModel:
    def __init__(self) -> None:
        self.device = "cuda:1"
        self.dtype = "torch.bfloat16"
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> str:
        self.generate_calls.append(kwargs)
        return "model-output"


class FakeCtcModel:
    def __init__(self) -> None:
        self.device = "cuda:0"
        self.dtype = "torch.float32"
        self.call_args: list[dict[str, Any]] = []

    def __call__(self, **kwargs: Any) -> Any:
        self.call_args.append(kwargs)
        return types.SimpleNamespace(logits="raw-logits")


def make_runtime(
    components: LoadedComponents,
) -> tuple[Transformers5Runtime, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []

    def loader(
        snapshot: SnapshotInfo,
        *,
        gpu_id: int,
        gpu_memory_utilization: float,
        options: ManifestAdapterOptions | None = None,
    ) -> LoadedComponents:
        calls.append(
            {
                "snapshot": snapshot,
                "gpu_id": gpu_id,
                "gpu_memory_utilization": gpu_memory_utilization,
                "options": options,
            }
        )
        return components

    runtime = Transformers5Runtime(loader=loader)
    return runtime, calls


def test_runtime_load_delegates_to_loader_with_options(
    tmp_path: Path,
) -> None:
    snapshot = voxtral_snapshot(tmp_path)
    processor = FakeProcessor()
    components = LoadedComponents(
        torch=FakeTorch(),
        processor=processor,
        model=FakeGenerateModel(),
        adapter="voxtral-realtime",
        model_task="voxtral_realtime",
        options=ManifestAdapterOptions(),
    )
    runtime, calls = make_runtime(components)
    options = ManifestAdapterOptions(batch_size=4)

    runtime.load(
        snapshot,
        gpu_id=1,
        gpu_memory_utilization=0.25,
        options=options,
    )

    assert calls == [
        {
            "snapshot": snapshot,
            "gpu_id": 1,
            "gpu_memory_utilization": 0.25,
            "options": options,
        }
    ]


def test_voxtral_generation_moves_inputs_and_decodes_batch() -> None:
    processor = FakeProcessor(outputs=[" hello ", "world"])
    model = FakeGenerateModel()
    components = LoadedComponents(
        torch=FakeTorch(),
        processor=processor,
        model=model,
        adapter="voxtral-realtime",
        model_task="voxtral_realtime",
        options=ManifestAdapterOptions(),
    )
    runtime, _ = make_runtime(components)
    snapshot = SnapshotInfo(
        path=Path("/tmp/snapshot"),
        adapter="voxtral-realtime",
        required_files=(),
        weight_files=(),
        eos_token_id=2,
        model_type="voxtral_realtime",
        architectures=("VoxtralRealtimeForConditionalGeneration",),
        model_task="voxtral_realtime",
        dtype="bfloat16",
    )
    runtime.load(
        snapshot, gpu_id=1, gpu_memory_utilization=0.5, options=None
    )
    first = np.zeros(800, dtype=np.float32)
    second = np.ones(1600, dtype=np.float32)

    outputs = runtime.generate_batch(
        [
            GenerationItem(audio=first, max_new_tokens=32),
            GenerationItem(audio=second, max_new_tokens=77),
        ],
        language="ar",
    )

    assert outputs == [" hello ", "world"]
    call_args, call_kwargs = processor.call_args[0]
    assert len(call_args) == 1
    assert len(call_args[0]) == 2
    assert call_args[0][0].shape == (800,)
    assert call_args[0][1].shape == (1600,)
    assert call_kwargs == {"return_tensors": "pt"}
    assert processor.batch.to_calls == [
        (("cuda:1",), {"dtype": "torch.bfloat16"})
    ]
    assert model.generate_calls == [
        {
            "input_ids": "ids",
            "attention_mask": "mask",
            "max_new_tokens": 77,
            "do_sample": False,
        }
    ]
    assert processor.decode_calls == [
        ("model-output", {"skip_special_tokens": True})
    ]


def test_whisper_seq2seq_generation_passes_language_when_prompt_enabled() -> None:
    processor = FakeProcessor(outputs=["hello"])
    model = FakeGenerateModel()
    components = LoadedComponents(
        torch=FakeTorch(),
        processor=processor,
        model=model,
        adapter="hf-generic",
        model_task="seq2seq",
        options=ManifestAdapterOptions(processor_padding=True),
        supports_language_prompt=True,
    )
    runtime, _ = make_runtime(components)
    runtime.load(
        SnapshotInfo(
            path=Path("/tmp/snapshot"),
            adapter="hf-generic",
            required_files=(),
            weight_files=(),
            eos_token_id=1,
            model_type="whisper",
            architectures=("WhisperForConditionalGeneration",),
            model_task="seq2seq",
            dtype="bfloat16",
        ),
        gpu_id=1,
        gpu_memory_utilization=0.5,
    )

    outputs = runtime.generate_batch(
        [GenerationItem(audio=np.zeros(1600, dtype=np.float32), max_new_tokens=44)],
        language="ar",
    )

    assert outputs == ["hello"]
    _, call_kwargs = processor.call_args[0]
    assert call_kwargs == {
        "audio": [call_kwargs["audio"][0]],
        "sampling_rate": 16_000,
        "return_tensors": "pt",
        "padding": "max_length",
    }
    assert isinstance(call_kwargs["audio"], list)
    assert call_kwargs["audio"][0].shape == (1600,)
    assert model.generate_calls[0]["language"] == "ar"
    assert model.generate_calls[0]["max_new_tokens"] == 44
    assert model.generate_calls[0]["do_sample"] is False
    assert processor.batch.to_calls == [
        (("cuda:1",), {"dtype": "torch.bfloat16"})
    ]
    assert processor.decode_calls == [
        ("model-output", {"skip_special_tokens": True})
    ]


def test_whisper_language_mode_none_omits_generate_language() -> None:
    processor = FakeProcessor(outputs=["hello"])
    model = FakeGenerateModel()
    components = LoadedComponents(
        torch=FakeTorch(),
        processor=processor,
        model=model,
        adapter="hf-generic",
        model_task="seq2seq",
        options=ManifestAdapterOptions(language_mode="none"),
        supports_language_prompt=True,
    )
    runtime, _ = make_runtime(components)
    runtime.load(
        SnapshotInfo(
            path=Path("/tmp/snapshot"),
            adapter="hf-generic",
            required_files=(),
            weight_files=(),
            eos_token_id=1,
            model_type="whisper",
            architectures=("WhisperForConditionalGeneration",),
            model_task="seq2seq",
            dtype="bfloat16",
        ),
        gpu_id=1,
        gpu_memory_utilization=0.5,
    )

    runtime.generate_batch(
        [GenerationItem(audio=np.zeros(1600, dtype=np.float32), max_new_tokens=44)],
        language="ar",
    )

    assert "language" not in model.generate_calls[0]


def test_non_whisper_seq2seq_uses_manifest_padding_without_language() -> None:
    processor = FakeProcessor(outputs=["bonjour"])
    model = FakeGenerateModel()
    components = LoadedComponents(
        torch=FakeTorch(),
        processor=processor,
        model=model,
        adapter="hf-generic",
        model_task="seq2seq",
        options=ManifestAdapterOptions(processor_padding=False),
        supports_language_prompt=False,
    )
    runtime, _ = make_runtime(components)
    runtime.load(
        SnapshotInfo(
            path=Path("/tmp/snapshot"),
            adapter="hf-generic",
            required_files=(),
            weight_files=(),
            eos_token_id=1,
            model_type="speech_to_text",
            architectures=("Speech2TextForConditionalGeneration",),
            model_task="seq2seq",
            dtype="bfloat16",
        ),
        gpu_id=1,
        gpu_memory_utilization=0.5,
    )

    runtime.generate_batch(
        [GenerationItem(audio=np.zeros(1600, dtype=np.float32), max_new_tokens=44)],
        language="fr",
    )

    _, call_kwargs = processor.call_args[0]
    assert call_kwargs["padding"] is False
    assert call_kwargs["sampling_rate"] == 16_000
    assert "language" not in model.generate_calls[0]


def test_ctc_generation_argmaxes_logits_and_decodes() -> None:
    processor = FakeProcessor(outputs=["transcript"])
    model = FakeCtcModel()
    fake_torch = FakeTorch()
    components = LoadedComponents(
        torch=fake_torch,
        processor=processor,
        model=model,
        adapter="hf-generic",
        model_task="ctc",
        options=ManifestAdapterOptions(processor_padding=True),
    )
    runtime, _ = make_runtime(components)
    runtime.load(
        SnapshotInfo(
            path=Path("/tmp/snapshot"),
            adapter="hf-generic",
            required_files=(),
            weight_files=(),
            eos_token_id=None,
            model_type="wav2vec2",
            architectures=("Wav2Vec2ForCTC",),
            model_task="ctc",
            dtype="bfloat16",
        ),
        gpu_id=1,
        gpu_memory_utilization=0.5,
    )

    outputs = runtime.generate_batch(
        [GenerationItem(audio=np.zeros(1600, dtype=np.float32), max_new_tokens=32)],
        language="en",
    )

    assert outputs == ["transcript"]
    assert model.call_args == [
        {"input_ids": "ids", "attention_mask": "mask"}
    ]
    assert processor.batch.to_calls == [
        (("cuda:0",), {"dtype": "torch.float32"})
    ]
    assert processor.decode_calls == [
        (("argmax", "raw-logits", -1), {"skip_special_tokens": True})
    ]


def test_runtime_generate_validates_loaded_state_and_inputs() -> None:
    components = LoadedComponents(
        torch=FakeTorch(),
        processor=FakeProcessor(),
        model=FakeGenerateModel(),
        adapter="voxtral-realtime",
        model_task="voxtral_realtime",
        options=ManifestAdapterOptions(),
    )

    unloaded, _ = make_runtime(components)
    with pytest.raises(RuntimeError, match="not loaded"):
        unloaded.generate_batch(
            [GenerationItem(audio=np.zeros(1, dtype=np.float32), max_new_tokens=1)],
            language=None,
        )

    runtime, _ = make_runtime(components)
    runtime.load(
        SnapshotInfo(
            path=Path("/tmp/snapshot"),
            adapter="voxtral-realtime",
            required_files=(),
            weight_files=(),
            eos_token_id=None,
            model_type="voxtral_realtime",
            architectures=("VoxtralRealtimeForConditionalGeneration",),
            model_task="voxtral_realtime",
            dtype="bfloat16",
        ),
        gpu_id=0,
        gpu_memory_utilization=0.5,
    )
    assert runtime.generate_batch([], language=None) == []
    with pytest.raises(ValueError, match="max_new_tokens"):
        runtime.generate_batch(
            [GenerationItem(audio=np.zeros(1, dtype=np.float32), max_new_tokens=0)],
            language=None,
        )
    with pytest.raises(ValueError, match="audio"):
        runtime.generate_batch(
            [GenerationItem(audio=np.zeros(0, dtype=np.float32), max_new_tokens=1)],
            language=None,
        )
