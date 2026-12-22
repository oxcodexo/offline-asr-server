from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from asr_worker_qwen_hf.snapshot import (
    SnapshotValidationError,
    resolve_eos_token_id,
    validate_snapshot,
)
from tests.qwen_hf_support import (
    FIHIRIA_REQUIRED_FILES,
    MOULSOT_REQUIRED_FILES,
    write_qwen_snapshot,
)


@pytest.mark.parametrize(
    ("adapter", "required_files"),
    [
        ("fihria", FIHIRIA_REQUIRED_FILES),
        ("moulsot", MOULSOT_REQUIRED_FILES),
    ],
)
def test_valid_snapshot_is_accepted_and_records_adapter_metadata(
    tmp_path: Path, adapter: str, required_files: tuple[str, ...]
) -> None:
    snapshot = write_qwen_snapshot(tmp_path / adapter, adapter=adapter)

    info = validate_snapshot(snapshot, adapter=adapter)

    assert info.path == snapshot.resolve()
    assert info.adapter == adapter
    assert info.required_files == required_files
    assert info.weight_files == (snapshot.resolve() / "model.safetensors",)
    assert info.eos_token_id in (2, 151645)


def test_tokenizer_config_drives_eos_token_id_for_each_model(tmp_path: Path) -> None:
    fihria = write_qwen_snapshot(
        tmp_path / "fihria", adapter="fihria", eos_token_id=2
    )
    moulsot = write_qwen_snapshot(
        tmp_path / "moulsot", adapter="moulsot", eos_token_id=151645
    )
    custom = write_qwen_snapshot(
        tmp_path / "custom", adapter="fihria", eos_token_id=77
    )

    assert resolve_eos_token_id(fihria) == 2
    assert resolve_eos_token_id(moulsot) == 151645
    assert resolve_eos_token_id(custom) == 77


@pytest.mark.parametrize(
    "missing",
    [
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "chat_template.json",
        "model.safetensors",
    ],
)
def test_missing_required_snapshot_files_fail_clearly(
    tmp_path: Path, missing: str
) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "fihria", omit=(missing,))

    with pytest.raises(SnapshotValidationError) as excinfo:
        validate_snapshot(snapshot, adapter="fihria")

    assert missing in str(excinfo.value)
    assert excinfo.value.code == "invalid_snapshot"
    assert excinfo.value.status_code == 422
    assert excinfo.value.retryable is False


def test_moulsot_requires_added_tokens_custom_tokenizer_file(tmp_path: Path) -> None:
    snapshot = write_qwen_snapshot(
        tmp_path / "moulsot", adapter="moulsot", omit=("added_tokens.json",)
    )

    with pytest.raises(SnapshotValidationError, match="added_tokens.json"):
        validate_snapshot(snapshot, adapter="moulsot")


def test_invalid_json_snapshot_file_fails_clearly(tmp_path: Path) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "fihria")
    (snapshot / "config.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="config.json"):
        validate_snapshot(snapshot, adapter="fihria")


def test_non_qwen3_asr_config_is_rejected(tmp_path: Path) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "fihria")
    (snapshot / "config.json").write_text(
        json.dumps({"model_type": "whisper", "architectures": ["WhisperForCTC"]}),
        encoding="utf-8",
    )

    with pytest.raises(SnapshotValidationError, match="Qwen3 ASR"):
        validate_snapshot(snapshot, adapter="fihria")


def test_non_bf16_weights_are_rejected(tmp_path: Path) -> None:
    snapshot = write_qwen_snapshot(
        tmp_path / "fihria", weight_dtype="F32"
    )

    with pytest.raises(SnapshotValidationError, match="BF16"):
        validate_snapshot(snapshot, adapter="fihria")


def test_config_without_declared_bf16_dtype_is_rejected(tmp_path: Path) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "fihria")
    config = json.loads((snapshot / "config.json").read_text(encoding="utf-8"))
    config.pop("dtype")
    (snapshot / "config.json").write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match="bfloat16"):
        validate_snapshot(snapshot, adapter="fihria")


def test_truncated_weight_file_is_rejected(tmp_path: Path) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "fihria")
    weight_path = snapshot / "model.safetensors"
    weight_path.write_bytes(weight_path.read_bytes()[:-1])

    with pytest.raises(SnapshotValidationError, match="truncated"):
        validate_snapshot(snapshot, adapter="fihria")


@pytest.mark.parametrize(
    ("name", "content", "match"),
    [
        ("vocab.json", "{}", "vocab.json"),
        ("tokenizer.json", "[]", "tokenizer.json"),
        ("merges.txt", " \n", "merges.txt"),
    ],
)
def test_invalid_tokenizer_artifacts_are_rejected(
    tmp_path: Path, name: str, content: str, match: str
) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "fihria")
    (snapshot / name).write_text(content, encoding="utf-8")

    with pytest.raises(SnapshotValidationError, match=match):
        validate_snapshot(snapshot, adapter="fihria")


@pytest.mark.parametrize(
    "corrupt_bytes",
    [
        b"short",
        b"\xff" * 16,
        (8).to_bytes(8, "little") + b"notjson",
    ],
)
def test_corrupted_safetensors_header_is_rejected(
    tmp_path: Path, corrupt_bytes: bytes
) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "fihria")
    (snapshot / "model.safetensors").write_bytes(corrupt_bytes)

    with pytest.raises(SnapshotValidationError):
        validate_snapshot(snapshot, adapter="fihria")


def test_sharded_bf16_snapshot_is_supported_and_missing_shard_fails(
    tmp_path: Path,
) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "sharded", sharded=True)
    info = validate_snapshot(snapshot, adapter="fihria")
    assert {path.name for path in info.weight_files} == {
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    }

    (snapshot / "model-00002-of-00002.safetensors").unlink()
    with pytest.raises(SnapshotValidationError, match="model-00002-of-00002"):
        validate_snapshot(snapshot, adapter="fihria")


def test_direct_weights_take_precedence_over_stale_sharded_index(
    tmp_path: Path,
) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "moulsot", adapter="moulsot")
    (snapshot / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {"a": "model-00001-of-00002.safetensors"},
            }
        ),
        encoding="utf-8",
    )

    info = validate_snapshot(snapshot, adapter="moulsot")

    assert info.weight_files == (snapshot.resolve() / "model.safetensors",)


def test_broken_symlink_snapshot_file_is_rejected(tmp_path: Path) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "fihria")
    target = snapshot / "vocab.json"
    target.unlink()
    target.symlink_to(snapshot / "missing-target.json")

    with pytest.raises(SnapshotValidationError, match="vocab.json"):
        validate_snapshot(snapshot, adapter="fihria")


def test_read_only_snapshot_validates_without_writing(tmp_path: Path) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "readonly")
    before = {path.name: path.stat().st_mtime_ns for path in snapshot.iterdir()}
    for path in snapshot.iterdir():
        path.chmod(0o444)
    snapshot.chmod(0o555)

    try:
        info = validate_snapshot(snapshot, adapter="fihria")
        after = {path.name: path.stat().st_mtime_ns for path in snapshot.iterdir()}
        assert info.adapter == "fihria"
        assert after == before
    finally:
        snapshot.chmod(0o755)
        for path in snapshot.iterdir():
            path.chmod(0o644)


def test_eos_token_id_is_resolved_from_added_tokens_not_hardcoded(
    tmp_path: Path,
) -> None:
    snapshot = write_qwen_snapshot(
        tmp_path / "fihria", eos_token_id=1234, omit=("added_tokens.json",)
    )
    (snapshot / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "added_tokens_decoder": {
                    "1234": {"content": "<|im_end|>", "special": True}
                },
            }
        ),
        encoding="utf-8",
    )
    (snapshot / "tokenizer.json").write_text(
        json.dumps(
            {
                "added_tokens": [
                    {"id": 1234, "content": "<|im_end|>", "special": True}
                ]
            }
        ),
        encoding="utf-8",
    )
    (snapshot / "vocab.json").write_text("{}", encoding="utf-8")

    assert resolve_eos_token_id(snapshot) == 1234


def test_unreadable_snapshot_file_fails_clearly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = write_qwen_snapshot(tmp_path / "fihria")
    original_open = Path.open

    def failing_open(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name == "vocab.json":
            raise PermissionError("permission denied")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", failing_open)

    with pytest.raises(SnapshotValidationError, match="vocab.json"):
        validate_snapshot(snapshot, adapter="fihria")
