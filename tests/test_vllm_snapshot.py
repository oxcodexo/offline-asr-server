from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Any

import pytest

from asr_worker_vllm.snapshot import (
    REQUIRED_SNAPSHOT_FILES,
    SnapshotValidationError,
    validate_snapshot,
)
from tests.vllm_support import safetensors_bytes, write_vllm_snapshot


@pytest.mark.parametrize(
    ("layout", "expected_weights"),
    [
        ("consolidated", ["consolidated.safetensors"]),
        ("direct", ["model.safetensors"]),
        (
            "hf_sharded",
            [
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ],
        ),
        (
            "consolidated_sharded",
            [
                "consolidated-00001-of-00002.safetensors",
                "consolidated-00002-of-00002.safetensors",
            ],
        ),
    ],
)
def test_valid_voxtral_snapshot_layouts_are_accepted(
    tmp_path: Path, layout: str, expected_weights: list[str]
) -> None:
    snapshot = write_vllm_snapshot(tmp_path / layout, layout=layout)

    info = validate_snapshot(snapshot, adapter="voxtral-vllm")

    assert info.path == snapshot.resolve()
    assert info.adapter == "voxtral-vllm"
    assert info.required_files == REQUIRED_SNAPSHOT_FILES
    assert [path.name for path in info.weight_files] == expected_weights
    assert info.max_position_embeddings == 32_768


@pytest.mark.parametrize("dtype_field", ["bfloat16", "bf16"])
def test_snapshot_accepts_declared_bf16_dtype_spellings(
    tmp_path: Path, dtype_field: str
) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot",
        files={
            "config.json": {
                "architectures": ["VoxtralForConditionalGeneration"],
                "model_type": "voxtral",
                "torch_dtype": dtype_field,
            }
        },
    )

    info = validate_snapshot(snapshot, adapter="voxtral-vllm")

    assert info.max_position_embeddings == 32_768


def test_optional_snapshot_metadata_files_may_be_absent(tmp_path: Path) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot",
        omit=("preprocessor_config.json", "generation_config.json"),
    )

    info = validate_snapshot(snapshot, adapter="voxtral-vllm")

    assert info.weight_files == (snapshot.resolve() / "consolidated.safetensors",)


@pytest.mark.parametrize("missing", REQUIRED_SNAPSHOT_FILES)
def test_missing_required_snapshot_files_fail_clearly(
    tmp_path: Path, missing: str
) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot", omit=(missing,))

    with pytest.raises(SnapshotValidationError) as excinfo:
        validate_snapshot(snapshot, adapter="voxtral-vllm")

    assert missing in str(excinfo.value)
    assert excinfo.value.code == "invalid_snapshot"
    assert excinfo.value.status_code == 422
    assert excinfo.value.retryable is False


def test_missing_weights_fail_clearly(tmp_path: Path) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot", omit=("consolidated.safetensors",)
    )

    with pytest.raises(SnapshotValidationError, match="safetensors") as excinfo:
        validate_snapshot(snapshot, adapter="voxtral-vllm")

    assert excinfo.value.code == "invalid_snapshot"


def test_missing_or_non_directory_snapshot_fails_clearly(tmp_path: Path) -> None:
    with pytest.raises(SnapshotValidationError, match="does not exist"):
        validate_snapshot(tmp_path / "missing", adapter="voxtral-vllm")

    file_path = tmp_path / "not-a-directory"
    file_path.write_text("x", encoding="utf-8")
    with pytest.raises(SnapshotValidationError, match="not a directory"):
        validate_snapshot(file_path, adapter="voxtral-vllm")


def test_unknown_adapter_is_rejected(tmp_path: Path) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")

    with pytest.raises(SnapshotValidationError, match="unknown worker-vllm adapter"):
        validate_snapshot(snapshot, adapter="fihria")


@pytest.mark.parametrize(
    "name",
    [
        "config.json",
        "params.json",
        "tekken.json",
        "preprocessor_config.json",
        "generation_config.json",
    ],
)
def test_invalid_json_snapshot_files_fail_clearly(
    tmp_path: Path, name: str
) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    (snapshot / name).write_text("{not json", encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match=name) as excinfo:
        validate_snapshot(snapshot, adapter="voxtral-vllm")

    assert "not valid JSON" in str(excinfo.value)


@pytest.mark.parametrize(
    "config",
    [
        {
            "architectures": ["VoxtralForConditionalGeneration"],
            "model_type": "whisper",
            "torch_dtype": "bfloat16",
        },
        {
            "architectures": ["WhisperForConditionalGeneration"],
            "model_type": "voxtral",
            "torch_dtype": "bfloat16",
        },
        {
            "architectures": ["VoxtralForConditionalGeneration"],
            "model_type": "voxtral",
            "torch_dtype": "float16",
        },
        {
            "architectures": ["VoxtralForConditionalGeneration"],
            "model_type": "voxtral",
        },
        {
            "architectures": ["VoxtralForConditionalGeneration"],
            "model_type": "voxtral",
            "torch_dtype": "bfloat16",
            "text_config": "wrong",
        },
        {
            "architectures": ["VoxtralForConditionalGeneration"],
            "model_type": "voxtral",
            "torch_dtype": "bfloat16",
            "audio_config": [],
        },
    ],
)
def test_invalid_voxtral_configs_are_rejected(
    tmp_path: Path, config: dict[str, Any]
) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot", files={"config.json": config}
    )

    with pytest.raises(SnapshotValidationError, match="config"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


@pytest.mark.parametrize(
    "params",
    [
        {},
        {"max_position_embeddings": 0},
        {"max_position_embeddings": -1},
        {"max_position_embeddings": True},
        {"max_position_embeddings": 32_768, "vocab_size": 0},
        {"max_position_embeddings": 32_768, "vocab_size": "large"},
    ],
)
def test_invalid_params_are_rejected(
    tmp_path: Path, params: dict[str, Any]
) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot", files={"params.json": params}
    )

    with pytest.raises(SnapshotValidationError, match="params.json"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


@pytest.mark.parametrize(
    "tekken",
    [
        {"config": {}, "vocab": []},
        {"config": {}, "vocab": "not-a-list"},
        {"vocab": [{"rank": 0}]},
        {"config": {}, "vocab": [{"rank": 0}], "audio": "wrong"},
        {
            "config": {},
            "vocab": [{"rank": 0}],
            "audio": {"sampling_rate": 8_000},
        },
    ],
)
def test_invalid_tekken_files_are_rejected(
    tmp_path: Path, tekken: dict[str, Any]
) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot", files={"tekken.json": tekken}
    )

    with pytest.raises(SnapshotValidationError, match="tekken.json"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


@pytest.mark.parametrize(
    "preprocessor",
    [
        {"chunk_length": 30, "sampling_rate": 8_000},
        {"chunk_length": 15, "sampling_rate": 16_000},
    ],
)
def test_invalid_optional_preprocessor_metadata_is_rejected(
    tmp_path: Path, preprocessor: dict[str, Any]
) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot",
        files={"preprocessor_config.json": preprocessor},
    )

    with pytest.raises(SnapshotValidationError, match="preprocessor_config.json"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


def test_invalid_generation_config_is_rejected(tmp_path: Path) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    (snapshot / "generation_config.json").write_text("[]", encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="generation_config.json"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


def test_non_bf16_weights_are_rejected(tmp_path: Path) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot", tensors={"model.embed_tokens.weight": "F32"}
    )

    with pytest.raises(SnapshotValidationError, match="BF16"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


def test_allowed_f32_audio_positional_embedding_is_accepted_with_bf16(
    tmp_path: Path,
) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot",
        layout="hf_sharded",
        tensors={
            "model.embed_tokens.weight": "BF16",
            "audio_tower.embed_positions.weight": "F32",
        },
    )

    info = validate_snapshot(snapshot, adapter="voxtral-vllm")

    assert len(info.weight_files) == 2


def test_f32_audio_position_embedding_only_file_is_rejected(
    tmp_path: Path,
) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot",
        tensors={"audio_tower.embed_positions.weight": "F32"},
    )

    with pytest.raises(SnapshotValidationError, match="BF16"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


@pytest.mark.parametrize(
    "corrupt_bytes",
    [
        b"short",
        struct.pack("<Q", 0),
        struct.pack("<Q", 1_000_000_000) + b"{}",
        struct.pack("<Q", 4) + b"notj",
        struct.pack("<Q", 2) + b"[]",
        safetensors_bytes()[:-1],
    ],
)
def test_corrupt_or_truncated_weight_files_are_rejected(
    tmp_path: Path, corrupt_bytes: bytes
) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    (snapshot / "consolidated.safetensors").write_bytes(corrupt_bytes)

    with pytest.raises(SnapshotValidationError):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


def test_weight_file_with_no_tensors_is_rejected(tmp_path: Path) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    header = json.dumps({"__metadata__": {"format": "pt"}}).encode("utf-8")
    (snapshot / "consolidated.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header
    )

    with pytest.raises(SnapshotValidationError, match="contains no tensors"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


@pytest.mark.parametrize(
    "header",
    [
        {"weight": "not-an-object"},
        {"weight": {"dtype": "BF16", "data_offsets": [0]}},
        {"weight": {"dtype": "BF16", "data_offsets": ["0", 2]}},
        {"weight": {"dtype": "BF16", "data_offsets": [-1, 2]}},
        {"weight": {"dtype": "BF16", "data_offsets": [2, 1]}},
        {"weight": {"dtype": "BNF16", "data_offsets": [0, 2]}},
    ],
)
def test_malformed_safetensors_tensor_headers_are_rejected(
    tmp_path: Path, header: dict[str, Any]
) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    header_bytes = json.dumps(header).encode("utf-8")
    (snapshot / "consolidated.safetensors").write_bytes(
        struct.pack("<Q", len(header_bytes)) + header_bytes + b"\x00\x00"
    )

    with pytest.raises(SnapshotValidationError):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


def test_hf_index_missing_shard_and_invalid_paths_are_rejected(
    tmp_path: Path,
) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot",
        layout="hf_sharded",
        omit=("model-00002-of-00002.safetensors",),
    )

    with pytest.raises(SnapshotValidationError, match="model-00002-of-00002"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")

    bad_index = tmp_path / "bad-index"
    write_vllm_snapshot(bad_index, layout="direct")
    (bad_index / "model.safetensors").unlink()
    (bad_index / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../escape.safetensors"}}),
        encoding="utf-8",
    )
    with pytest.raises(SnapshotValidationError, match="invalid shard path"):
        validate_snapshot(bad_index, adapter="voxtral-vllm")


def test_corrupt_hf_weight_index_is_rejected(tmp_path: Path) -> None:
    snapshot = write_vllm_snapshot(
        tmp_path / "snapshot",
        layout="hf_sharded",
        omit=("model.safetensors.index.json",),
    )
    # Without its index, the sharded files are not recognized as weights.
    with pytest.raises(SnapshotValidationError, match="missing BF16 safetensors"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")

    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {}}), encoding="utf-8"
    )
    with pytest.raises(SnapshotValidationError, match="index"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


def test_direct_weights_take_precedence_over_broken_sharded_index(
    tmp_path: Path,
) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot", layout="direct")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "missing.safetensors"}}),
        encoding="utf-8",
    )

    info = validate_snapshot(snapshot, adapter="voxtral-vllm")

    assert info.weight_files == (snapshot.resolve() / "model.safetensors",)


def test_consolidated_weights_take_precedence_over_sharded_layout(
    tmp_path: Path,
) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "../bad.safetensors"}}),
        encoding="utf-8",
    )

    info = validate_snapshot(snapshot, adapter="voxtral-vllm")

    assert info.weight_files == (snapshot.resolve() / "consolidated.safetensors",)


def test_broken_symlink_snapshot_file_is_rejected(tmp_path: Path) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    target = snapshot / "tekken.json"
    target.unlink()
    target.symlink_to(snapshot / "missing.json")

    with pytest.raises(SnapshotValidationError, match="tekken.json"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


def test_unreadable_snapshot_file_fails_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    original_open = Path.open

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "params.json":
            raise PermissionError("permission denied")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)

    with pytest.raises(SnapshotValidationError, match="params.json"):
        validate_snapshot(snapshot, adapter="voxtral-vllm")


def test_read_only_snapshot_validates_without_writing(tmp_path: Path) -> None:
    snapshot = write_vllm_snapshot(tmp_path / "snapshot")
    before = {path.name: path.stat().st_mtime_ns for path in snapshot.iterdir()}
    for path in snapshot.iterdir():
        path.chmod(0o444)
    snapshot.chmod(0o555)

    try:
        info = validate_snapshot(snapshot, adapter="voxtral-vllm")
        after = {path.name: path.stat().st_mtime_ns for path in snapshot.iterdir()}
        assert info.adapter == "voxtral-vllm"
        assert after == before
    finally:
        snapshot.chmod(0o755)
        for path in snapshot.iterdir():
            path.chmod(0o644)
