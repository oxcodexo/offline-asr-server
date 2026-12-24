from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from asr_worker_transformers5.errors import SnapshotValidationError
from asr_worker_transformers5.parsing import ManifestAdapterOptions
from asr_worker_transformers5.snapshot import (
    ARCHITECTURE_FAMILIES,
    REQUIRED_FILES_BY_ADAPTER,
    SUPPORTED_ARCHITECTURES,
    validate_snapshot,
)
from tests.transformers5_support import (
    safetensors_bytes,
    write_generic_snapshot,
    write_local_module,
    write_voxtral_snapshot,
)


@pytest.mark.parametrize("variant", ["realtime", "arabic"])
def test_voxtral_snapshot_is_validated_and_records_metadata(
    tmp_path: Path, variant: str
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / variant, variant=variant)

    info = validate_snapshot(snapshot, adapter="voxtral-realtime")

    assert info.path == snapshot.resolve()
    assert info.adapter == "voxtral-realtime"
    assert info.required_files == REQUIRED_FILES_BY_ADAPTER["voxtral-realtime"]
    assert info.weight_files == (snapshot.resolve() / "model.safetensors",)
    assert info.model_type == "voxtral_realtime"
    assert info.architectures == ("VoxtralRealtimeForConditionalGeneration",)
    assert info.model_task == "voxtral_realtime"
    assert info.dtype == "bfloat16"
    assert info.eos_token_id == 2
    assert info.trust_local_code is False


def test_voxtral_generation_and_processor_configs_are_optional(
    tmp_path: Path,
) -> None:
    snapshot = write_voxtral_snapshot(
        tmp_path / "minimal",
        include_generation_config=False,
        include_processor_config=False,
    )

    info = validate_snapshot(snapshot, adapter="voxtral-realtime")

    assert info.eos_token_id == 2
    assert info.adapter == "voxtral-realtime"


@pytest.mark.parametrize(
    "missing",
    ["config.json", "params.json", "tekken.json", "model.safetensors"],
)
def test_missing_voxtral_snapshot_files_fail_clearly(
    tmp_path: Path, missing: str
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot", omit=(missing,))

    with pytest.raises(SnapshotValidationError) as excinfo:
        validate_snapshot(snapshot, adapter="voxtral-realtime")

    assert missing in str(excinfo.value)
    assert excinfo.value.code == "invalid_snapshot"
    assert excinfo.value.status_code == 422
    assert excinfo.value.retryable is False


def test_invalid_voxtral_snapshot_json_fails_clearly(tmp_path: Path) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    (snapshot / "config.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="config.json"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")

    (snapshot / "config.json").write_text("[]", encoding="utf-8")
    with pytest.raises(SnapshotValidationError, match="config.json.*JSON object"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


def test_wrong_voxtral_architecture_and_model_type_are_rejected(
    tmp_path: Path,
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    config_path = snapshot / "config.json"
    original = json.loads(config_path.read_text(encoding="utf-8"))

    config_path.write_text(
        json.dumps({**original, "model_type": "whisper"}), encoding="utf-8"
    )
    with pytest.raises(SnapshotValidationError, match="Voxtral Realtime"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")

    config_path.write_text(
        json.dumps(
            {
                **original,
                "architectures": ["WhisperForConditionalGeneration"],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(SnapshotValidationError, match="Voxtral Realtime"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


def test_voxtral_config_must_declare_bf16_and_required_sections(
    tmp_path: Path,
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    config_path = snapshot / "config.json"
    original = json.loads(config_path.read_text(encoding="utf-8"))

    mutations: list[tuple[Callable[[dict[str, Any]], Any], str]] = [
        (lambda c: c.pop("dtype"), "bfloat16"),
        (lambda c: c.update(dtype="float16"), "bfloat16"),
        (lambda c: c.pop("text_config"), "text_config"),
        (lambda c: c.pop("audio_config"), "audio_config"),
        (
            lambda c: c["text_config"].update(vocab_size=0),
            "vocab_size",
        ),
    ]
    for mutation, match in mutations:
        mutated = json.loads(json.dumps(original))
        mutation(mutated)
        config_path.write_text(json.dumps(mutated), encoding="utf-8")
        with pytest.raises(SnapshotValidationError, match=match):
            validate_snapshot(snapshot, adapter="voxtral-realtime")


def test_voxtral_rejects_auto_map_custom_code(tmp_path: Path) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    config_path = snapshot / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["auto_map"] = {"AutoModel": "modeling_custom.CustomModel"}
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="auto_map"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


def test_voxtral_params_size_and_length_are_validated(tmp_path: Path) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    params_path = snapshot / "params.json"

    params_path.write_text(
        json.dumps({"vocab_size": 131_072}), encoding="utf-8"
    )
    with pytest.raises(SnapshotValidationError, match="model_max_length"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")

    params_path.write_text(
        json.dumps({"vocab_size": 0, "model_max_length": 131_072}),
        encoding="utf-8",
    )
    with pytest.raises(SnapshotValidationError, match="vocab_size"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (lambda t: t.update(vocab=[]), "vocab"),
        (lambda t: t.pop("config"), "config"),
        (lambda t: t["audio"].update(sampling_rate=8_000), "sampling_rate"),
        (
            lambda t: t["audio"]["audio_encoding_config"].update(hop_length=320),
            "hop_length",
        ),
    ],
)
def test_voxtral_tekken_metadata_is_validated(
    tmp_path: Path, mutation: Any, match: str
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    tekken_path = snapshot / "tekken.json"
    tekken = json.loads(tekken_path.read_text(encoding="utf-8"))
    mutation(tekken)
    tekken_path.write_text(json.dumps(tekken), encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match=match):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


@pytest.mark.parametrize(
    ("mutation", "match"),
    [
        (
            lambda p: p.update(processor_class="WhisperProcessor"),
            "VoxtralRealtimeProcessor",
        ),
        (
            lambda p: p["feature_extractor"].update(sampling_rate=8_000),
            "sampling_rate",
        ),
        (
            lambda p: p["feature_extractor"].update(hop_length=320),
            "hop_length",
        ),
        (
            lambda p: p.pop("feature_extractor"),
            "feature_extractor",
        ),
    ],
)
def test_voxtral_processor_config_is_validated(
    tmp_path: Path, mutation: Any, match: str
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    processor_path = snapshot / "processor_config.json"
    processor = json.loads(processor_path.read_text(encoding="utf-8"))
    mutation(processor)
    processor_path.write_text(json.dumps(processor), encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match=match):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


def test_voxtral_rejects_non_bf16_weight_files(tmp_path: Path) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot", weight_dtype="F32")

    with pytest.raises(SnapshotValidationError, match="BF16"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


def test_sharded_voxtral_weights_are_supported_and_missing_shard_fails(
    tmp_path: Path,
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot", sharded=True)

    info = validate_snapshot(snapshot, adapter="voxtral-realtime")
    assert {path.name for path in info.weight_files} == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }

    (snapshot / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(SnapshotValidationError, match="model-00002-of-00002"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


def test_direct_voxtral_weights_take_precedence_over_stale_index(
    tmp_path: Path,
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {"a": "missing-shard.safetensors"},
            }
        ),
        encoding="utf-8",
    )

    info = validate_snapshot(snapshot, adapter="voxtral-realtime")

    assert info.weight_files == (snapshot.resolve() / "model.safetensors",)


@pytest.mark.parametrize(
    "weight_map",
    [
        {"a": 123},
        {"a": None},
        {"a": ["model-00001-of-00002.safetensors"]},
        {"a": ""},
        {"a": "model-00001-of-00002.safetensors", "b": 7},
    ],
)
def test_sharded_weights_reject_malformed_weight_map_values(
    tmp_path: Path, weight_map: dict[str, object]
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot", sharded=True)
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    with pytest.raises(SnapshotValidationError, match="weight_map"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


@pytest.mark.parametrize(
    ("adapter", "builder"),
    [
        (
            "voxtral-realtime",
            lambda path: write_voxtral_snapshot(path),
        ),
        (
            "hf-generic",
            lambda path: write_generic_snapshot(path),
        ),
    ],
)
@pytest.mark.parametrize(
    "corrupt_bytes",
    [
        b"short",
        (0).to_bytes(8, "little") + b"{}",
        (8).to_bytes(8, "little") + b"notjson",
        (8).to_bytes(8, "little") + b"{}",
    ],
)
def test_corrupted_safetensors_header_is_rejected(
    tmp_path: Path,
    adapter: str,
    builder: Any,
    corrupt_bytes: bytes,
) -> None:
    snapshot = builder(tmp_path / "snapshot")
    (snapshot / "model.safetensors").write_bytes(corrupt_bytes)

    with pytest.raises(SnapshotValidationError):
        validate_snapshot(snapshot, adapter=adapter)


def test_truncated_safetensors_file_is_rejected(tmp_path: Path) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    weight_path = snapshot / "model.safetensors"
    weight_path.write_bytes(weight_path.read_bytes()[:-1])

    with pytest.raises(SnapshotValidationError, match="truncated"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


def test_read_only_voxtral_snapshot_validates_without_writing(
    tmp_path: Path,
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    before = {path.name: path.stat().st_mtime_ns for path in snapshot.iterdir()}
    for path in snapshot.iterdir():
        path.chmod(0o444)
    snapshot.chmod(0o555)

    try:
        info = validate_snapshot(snapshot, adapter="voxtral-realtime")
        after = {path.name: path.stat().st_mtime_ns for path in snapshot.iterdir()}
        assert info.adapter == "voxtral-realtime"
        assert after == before
    finally:
        snapshot.chmod(0o755)
        for path in snapshot.iterdir():
            path.chmod(0o644)


def test_unreadable_voxtral_snapshot_file_fails_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")
    original_open = Path.open

    def failing_open(path: Path, *args: Any, **kwargs: Any) -> Any:
        if path.name == "tekken.json":
            raise PermissionError("permission denied")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)

    with pytest.raises(SnapshotValidationError, match="tekken.json"):
        validate_snapshot(snapshot, adapter="voxtral-realtime")


def test_unknown_adapter_is_rejected(tmp_path: Path) -> None:
    snapshot = write_voxtral_snapshot(tmp_path / "snapshot")

    with pytest.raises(SnapshotValidationError, match="unknown transformers5 adapter"):
        validate_snapshot(snapshot, adapter="not-an-adapter")


def test_missing_or_non_directory_snapshot_path_fails_clearly(
    tmp_path: Path,
) -> None:
    with pytest.raises(SnapshotValidationError, match="does not exist"):
        validate_snapshot(tmp_path / "missing", adapter="hf-generic")

    file_path = tmp_path / "file"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(SnapshotValidationError, match="not a directory"):
        validate_snapshot(file_path, adapter="hf-generic")


@pytest.mark.parametrize("architecture", sorted(ARCHITECTURE_FAMILIES))
def test_generic_snapshot_accepts_supported_architectures(
    tmp_path: Path, architecture: str
) -> None:
    snapshot = write_generic_snapshot(
        tmp_path / architecture, architecture=architecture
    )
    expected_task, expected_model_types = ARCHITECTURE_FAMILIES[architecture]

    info = validate_snapshot(snapshot, adapter="hf-generic")

    assert info.path == snapshot.resolve()
    assert info.adapter == "hf-generic"
    assert info.required_files == REQUIRED_FILES_BY_ADAPTER["hf-generic"]
    assert info.architectures == (architecture,)
    assert info.model_type == sorted(expected_model_types)[0]
    assert info.model_task == expected_task
    assert info.dtype == "bfloat16"
    assert info.eos_token_id == 50_257
    assert info.trust_local_code is False


def test_generic_snapshot_requires_config_and_tokenizer_or_processor(
    tmp_path: Path,
) -> None:
    snapshot = write_generic_snapshot(tmp_path / "snapshot")
    (snapshot / "config.json").unlink()
    with pytest.raises(SnapshotValidationError, match="config.json"):
        validate_snapshot(snapshot, adapter="hf-generic")

    snapshot = write_generic_snapshot(
        tmp_path / "no-tokenizer",
        omit=(
            "tokenizer.json",
            "tokenizer_config.json",
            "preprocessor_config.json",
            "processor_config.json",
        ),
    )
    with pytest.raises(
        SnapshotValidationError, match="tokenizer.json.*processor_config.json"
    ):
        validate_snapshot(snapshot, adapter="hf-generic")


def test_generic_snapshot_requires_known_architecture(tmp_path: Path) -> None:
    snapshot = write_generic_snapshot(tmp_path / "snapshot")
    (snapshot / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["MysteryForConditionalGeneration"],
                "model_type": "mystery",
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(SnapshotValidationError) as excinfo:
        validate_snapshot(snapshot, adapter="hf-generic")

    message = str(excinfo.value)
    assert "MysteryForConditionalGeneration" in message
    assert "supported architectures" in message
    assert "WhisperForConditionalGeneration" in message
    assert SUPPORTED_ARCHITECTURES


def test_generic_snapshot_requires_matching_model_type_and_task(
    tmp_path: Path,
) -> None:
    snapshot = write_generic_snapshot(
        tmp_path / "whisper", architecture="WhisperForConditionalGeneration"
    )
    config_path = snapshot / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["model_type"] = "wav2vec2"
    config_path.write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="does not match"):
        validate_snapshot(snapshot, adapter="hf-generic")

    ctc_snapshot = write_generic_snapshot(
        tmp_path / "ctc", architecture="Wav2Vec2ForCTC"
    )
    with pytest.raises(SnapshotValidationError, match="model_task"):
        validate_snapshot(
            ctc_snapshot,
            adapter="hf-generic",
            options=ManifestAdapterOptions(model_task="seq2seq"),
        )
    with pytest.raises(SnapshotValidationError, match="model_task"):
        validate_snapshot(
            write_generic_snapshot(
                tmp_path / "whisper2",
                architecture="WhisperForConditionalGeneration",
            ),
            adapter="hf-generic",
            options=ManifestAdapterOptions(model_task="ctc"),
        )


def test_generic_snapshot_validates_tokenizer_and_processor_artifacts(
    tmp_path: Path,
) -> None:
    snapshot = write_generic_snapshot(tmp_path / "snapshot")
    (snapshot / "tokenizer.json").write_text(
        json.dumps({"added_tokens": []}), encoding="utf-8"
    )
    with pytest.raises(SnapshotValidationError, match="tokenizer.json"):
        validate_snapshot(snapshot, adapter="hf-generic")

    snapshot = write_generic_snapshot(tmp_path / "processor")
    (snapshot / "preprocessor_config.json").write_text(
        json.dumps({"sampling_rate": 44_100}), encoding="utf-8"
    )
    with pytest.raises(SnapshotValidationError, match="sampling_rate"):
        validate_snapshot(snapshot, adapter="hf-generic")

    snapshot = write_generic_snapshot(tmp_path / "nested")
    (snapshot / "processor_config.json").write_text(
        json.dumps({"feature_extractor": {"sampling_rate": 8_000}}),
        encoding="utf-8",
    )
    with pytest.raises(
        SnapshotValidationError, match="feature_extractor.sampling_rate"
    ):
        validate_snapshot(snapshot, adapter="hf-generic")


@pytest.mark.parametrize("dtype", ["BF16", "F16", "F32"])
def test_generic_snapshot_accepts_supported_weight_dtypes(
    tmp_path: Path, dtype: str
) -> None:
    snapshot = write_generic_snapshot(tmp_path / dtype, weight_dtype=dtype)

    info = validate_snapshot(snapshot, adapter="hf-generic")

    assert info.weight_files == (snapshot.resolve() / "model.safetensors",)


def test_generic_snapshot_rejects_unsupported_weight_dtype(
    tmp_path: Path,
) -> None:
    snapshot = write_generic_snapshot(tmp_path / "snapshot", weight_dtype="I8")

    with pytest.raises(SnapshotValidationError, match="BF16"):
        validate_snapshot(snapshot, adapter="hf-generic")


def test_generic_snapshot_rejects_auto_map_without_explicit_local_opt_in(
    tmp_path: Path,
) -> None:
    snapshot = write_generic_snapshot(
        tmp_path / "snapshot",
        auto_map={"AutoModelForSpeechSeq2Seq": "modeling_custom.CustomModel"},
    )

    with pytest.raises(SnapshotValidationError, match="trust_local_code"):
        validate_snapshot(snapshot, adapter="hf-generic")

    with pytest.raises(SnapshotValidationError, match="missing|modeling_custom"):
        validate_snapshot(
            snapshot,
            adapter="hf-generic",
            options=ManifestAdapterOptions(trust_local_code=True),
        )


def test_generic_snapshot_accepts_audited_local_custom_code_opt_in(
    tmp_path: Path,
) -> None:
    snapshot = write_generic_snapshot(
        tmp_path / "snapshot",
        auto_map={"AutoModelForSpeechSeq2Seq": "modeling_custom.CustomModel"},
    )
    write_local_module(
        snapshot, module_name="modeling_custom", class_name="CustomModel"
    )

    info = validate_snapshot(
        snapshot,
        adapter="hf-generic",
        options=ManifestAdapterOptions(trust_local_code=True),
    )

    assert info.trust_local_code is True
    assert info.adapter == "hf-generic"


@pytest.mark.parametrize(
    "reference",
    [
        "https://example.invalid/remote--repo.CustomModel",
        "remote--org/modeling_custom.CustomModel",
        "../outside.CustomModel",
        "modeling_custom",
    ],
)
def test_generic_snapshot_rejects_remote_or_non_local_auto_map_paths(
    tmp_path: Path, reference: str
) -> None:
    snapshot = write_generic_snapshot(
        tmp_path / "snapshot",
        auto_map={"AutoModelForSpeechSeq2Seq": reference},
    )

    with pytest.raises(SnapshotValidationError, match="auto_map"):
        validate_snapshot(
            snapshot,
            adapter="hf-generic",
            options=ManifestAdapterOptions(trust_local_code=True),
        )


def test_generic_snapshot_detects_malformed_optional_json_artifacts(
    tmp_path: Path,
) -> None:
    snapshot = write_generic_snapshot(tmp_path / "snapshot")
    (snapshot / "generation_config.json").write_text("{broken", encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="generation_config.json"):
        validate_snapshot(snapshot, adapter="hf-generic")


def test_generic_snapshot_corrupt_weight_metadata_is_rejected(
    tmp_path: Path,
) -> None:
    snapshot = write_generic_snapshot(tmp_path / "snapshot")
    (snapshot / "model.safetensors").write_bytes(safetensors_bytes(dtype="I8"))

    with pytest.raises(SnapshotValidationError, match="BF16"):
        validate_snapshot(snapshot, adapter="hf-generic")
