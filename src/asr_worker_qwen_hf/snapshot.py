"""Read-only validation of local Qwen3-ASR Hugging Face snapshots."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr_worker_qwen_hf.errors import SnapshotValidationError

COMMON_REQUIRED_FILES = (
    "config.json",
    "generation_config.json",
    "preprocessor_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "chat_template.json",
)
REQUIRED_FILES_BY_ADAPTER: dict[str, tuple[str, ...]] = {
    "fihria": COMMON_REQUIRED_FILES,
    "moulsot": (*COMMON_REQUIRED_FILES, "added_tokens.json"),
}
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
END_OF_TURN_TOKEN = "<|im_end|>"


@dataclass(frozen=True)
class SnapshotInfo:
    path: Path
    adapter: str
    required_files: tuple[str, ...]
    weight_files: tuple[Path, ...]
    eos_token_id: int


def _read_bytes(directory: Path, name: str) -> bytes:
    target = directory / name
    try:
        if not target.is_file():
            raise SnapshotValidationError(
                f"snapshot file {name!r} is missing or not a regular readable file"
            )
        with target.open("rb") as handle:
            return handle.read()
    except SnapshotValidationError:
        raise
    except OSError:
        raise SnapshotValidationError(
            f"snapshot file {name!r} could not be read"
        ) from None


def _load_json(directory: Path, name: str) -> Any:
    raw = _read_bytes(directory, name)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise SnapshotValidationError(
            f"snapshot file {name!r} is not valid JSON"
        ) from None


def _token_from_entry(entry: Any) -> str | None:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        content = entry.get("content")
        if isinstance(content, str):
            return content
    return None


def _token_id_maps(directory: Path) -> list[dict[str, int]]:
    maps: list[dict[str, int]] = []

    tokenizer_config = _load_json(directory, "tokenizer_config.json")
    if not isinstance(tokenizer_config, dict):
        raise SnapshotValidationError("snapshot file 'tokenizer_config.json' must be an object")
    added_decoder = tokenizer_config.get("added_tokens_decoder")
    if isinstance(added_decoder, dict):
        tokens: dict[str, int] = {}
        for raw_id, entry in added_decoder.items():
            token = _token_from_entry(entry)
            if token is None:
                continue
            try:
                tokens[token] = int(raw_id)
            except (TypeError, ValueError):
                continue
        if tokens:
            maps.append(tokens)

    tokenizer = _load_json(directory, "tokenizer.json")
    if isinstance(tokenizer, dict):
        added_tokens = tokenizer.get("added_tokens")
        if isinstance(added_tokens, list):
            tokens = {}
            for entry in added_tokens:
                if not isinstance(entry, dict):
                    continue
                content = entry.get("content")
                token_id = entry.get("id")
                if isinstance(content, str) and isinstance(token_id, int):
                    tokens[content] = token_id
            if tokens:
                maps.append(tokens)
        model = tokenizer.get("model")
        if isinstance(model, dict):
            vocab = model.get("vocab")
            if isinstance(vocab, dict):
                tokens = {
                    token: token_id
                    for token, token_id in vocab.items()
                    if isinstance(token, str) and isinstance(token_id, int)
                }
                if tokens:
                    maps.append(tokens)

    added_tokens_path = directory / "added_tokens.json"
    if added_tokens_path.is_file():
        added_tokens = _load_json(directory, "added_tokens.json")
        if isinstance(added_tokens, dict):
            tokens = {
                token: token_id
                for token, token_id in added_tokens.items()
                if isinstance(token, str) and isinstance(token_id, int)
            }
            if tokens:
                maps.append(tokens)

    vocab = _load_json(directory, "vocab.json")
    if isinstance(vocab, dict):
        tokens = {
            token: token_id
            for token, token_id in vocab.items()
            if isinstance(token, str) and isinstance(token_id, int)
        }
        if tokens:
            maps.append(tokens)

    return maps


def _first_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, list):
        for item in value:
            if isinstance(item, int) and not isinstance(item, bool):
                return item
    return None


def _find_token_id(maps: list[dict[str, int]], token: str) -> int | None:
    for mapping in maps:
        token_id = mapping.get(token)
        if token_id is not None and token_id >= 0:
            return token_id
    return None


def resolve_eos_token_id(snapshot_path: Path) -> int:
    """Resolve the snapshot tokenizer's own end-of-turn token id."""

    directory = snapshot_path
    tokenizer_config = _load_json(directory, "tokenizer_config.json")
    if not isinstance(tokenizer_config, dict):
        raise SnapshotValidationError("snapshot file 'tokenizer_config.json' must be an object")
    maps = _token_id_maps(directory)

    eos_token = _token_from_entry(tokenizer_config.get("eos_token"))
    if eos_token is not None:
        token_id = _find_token_id(maps, eos_token)
        if token_id is not None:
            return token_id

    token_id = _find_token_id(maps, END_OF_TURN_TOKEN)
    if token_id is not None:
        return token_id

    configured = _first_int(tokenizer_config.get("eos_token_id"))
    if configured is not None and configured >= 0:
        return configured

    config_path = directory / "config.json"
    if config_path.is_file():
        config = _load_json(directory, "config.json")
        if isinstance(config, dict):
            configured = _first_int(config.get("eos_token_id"))
            if configured is not None and configured >= 0:
                return configured

    raise SnapshotValidationError(
        "snapshot tokenizer does not define an end-of-turn EOS token id"
    )


def _validate_config(directory: Path) -> None:
    config = _load_json(directory, "config.json")
    if not isinstance(config, dict):
        raise SnapshotValidationError("snapshot file 'config.json' must be an object")
    architectures = config.get("architectures")
    if config.get("model_type") != "qwen3_asr" or not (
        isinstance(architectures, list)
        and "Qwen3ASRForConditionalGeneration" in architectures
    ):
        raise SnapshotValidationError(
            "snapshot config is not a Qwen3 ASR model configuration"
        )
    declared_dtype = config.get("dtype", config.get("torch_dtype"))
    if declared_dtype is not None and str(declared_dtype).lower() not in {
        "bfloat16",
        "bf16",
    }:
        raise SnapshotValidationError(
            "snapshot config must declare bfloat16 (BF16) weights"
        )


def _validate_json_artifacts(directory: Path, required_files: tuple[str, ...]) -> None:
    payloads: dict[str, Any] = {}
    for name in required_files:
        if name.endswith(".json"):
            payload = _load_json(directory, name)
            if not isinstance(payload, dict):
                raise SnapshotValidationError(
                    f"snapshot file {name!r} must be a JSON object"
                )
            payloads[name] = payload
    if "chat_template.json" not in payloads or not isinstance(
        payloads["chat_template.json"].get("chat_template"), str
    ):
        raise SnapshotValidationError(
            "snapshot file 'chat_template.json' must define chat_template"
        )
    tokenizer = payloads.get("tokenizer.json")
    if tokenizer is not None and not isinstance(tokenizer.get("model"), dict):
        raise SnapshotValidationError(
            "snapshot file 'tokenizer.json' must define a tokenizer model"
        )
    vocab = payloads.get("vocab.json")
    if vocab is not None and not vocab:
        raise SnapshotValidationError("snapshot file 'vocab.json' must not be empty")
    merges = _read_bytes(directory, "merges.txt")
    if not merges.strip():
        raise SnapshotValidationError("snapshot file 'merges.txt' is empty")


def _validate_safetensors_file(path: Path) -> None:
    try:
        size = path.stat().st_size
        with path.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise SnapshotValidationError(
                    f"snapshot weight file {path.name!r} is too small"
                )
            header_length = struct.unpack("<Q", prefix)[0]
            if (
                header_length == 0
                or header_length > MAX_SAFETENSORS_HEADER_BYTES
                or 8 + header_length > size
            ):
                raise SnapshotValidationError(
                    f"snapshot weight file {path.name!r} has an invalid header length"
                )
            header_raw = handle.read(header_length)
    except SnapshotValidationError:
        raise
    except OSError:
        raise SnapshotValidationError(
            f"snapshot weight file {path.name!r} could not be read"
        ) from None

    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise SnapshotValidationError(
            f"snapshot weight file {path.name!r} has an invalid safetensors header"
        ) from None
    if not isinstance(header, dict):
        raise SnapshotValidationError(
            f"snapshot weight file {path.name!r} has an invalid safetensors header"
        )
    tensors = [
        value
        for name, value in header.items()
        if name != "__metadata__"
    ]
    if not tensors:
        raise SnapshotValidationError(
            f"snapshot weight file {path.name!r} contains no tensors"
        )
    data_start = 8 + header_length
    for tensor in tensors:
        if not isinstance(tensor, dict) or tensor.get("dtype") != "BF16":
            raise SnapshotValidationError(
                f"snapshot weight file {path.name!r} must contain BF16 weights"
            )
        offsets = tensor.get("data_offsets")
        if not (
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in offsets
            )
        ):
            raise SnapshotValidationError(
                f"snapshot weight file {path.name!r} has invalid tensor offsets"
            )
        start, end = offsets
        if start < 0 or end < start or data_start + end > size:
            raise SnapshotValidationError(
                f"snapshot weight file {path.name!r} is truncated or has invalid offsets"
            )


def _weight_files(directory: Path) -> tuple[Path, ...]:
    candidates: set[Path] = set()
    direct = directory / "model.safetensors"
    if direct.is_file():
        # Transformers prioritizes a direct model.safetensors file over a
        # sharded index. Some published snapshots (for example MoulSot v0.3)
        # keep a stale index alongside the single-file weights.
        candidates.add(direct)
    else:
        index = directory / "model.safetensors.index.json"
        if index.is_file():
            payload = _load_json(directory, "model.safetensors.index.json")
            weight_map = (
                payload.get("weight_map") if isinstance(payload, dict) else None
            )
            if not isinstance(weight_map, dict) or not weight_map:
                raise SnapshotValidationError(
                    "snapshot weight index 'model.safetensors.index.json' is invalid"
                )
            shard_names = {
                value for value in weight_map.values() if isinstance(value, str)
            }
            if not shard_names:
                raise SnapshotValidationError(
                    "snapshot weight index 'model.safetensors.index.json' has no shards"
                )
            for shard_name in sorted(shard_names):
                if Path(shard_name).name != shard_name:
                    raise SnapshotValidationError(
                        "snapshot weight index contains an invalid shard path"
                    )
                shard = directory / shard_name
                if not shard.is_file():
                    raise SnapshotValidationError(
                        f"snapshot weight shard {shard_name!r} is missing or unreadable"
                    )
                candidates.add(shard)

    if not candidates:
        raise SnapshotValidationError(
            "snapshot is missing BF16 safetensors weights "
            "(model.safetensors or model.safetensors.index.json)"
        )
    ordered = tuple(sorted(candidates, key=lambda item: item.name))
    for weight_file in ordered:
        _validate_safetensors_file(weight_file)
    return ordered


def validate_snapshot(snapshot_path: Path, *, adapter: str) -> SnapshotInfo:
    """Validate the read-only snapshot required by the selected adapter."""

    try:
        resolved = snapshot_path.resolve(strict=True)
    except OSError:
        raise SnapshotValidationError(
            "model snapshot directory does not exist or cannot be resolved"
        ) from None
    if not resolved.is_dir():
        raise SnapshotValidationError("model snapshot path is not a directory")
    required_files = REQUIRED_FILES_BY_ADAPTER.get(adapter)
    if required_files is None:
        raise SnapshotValidationError(
            f"unknown qwen-hf adapter {adapter!r}"
        )

    for name in required_files:
        _read_bytes(resolved, name)
    _validate_json_artifacts(resolved, required_files)
    _validate_config(resolved)
    eos_token_id = resolve_eos_token_id(resolved)
    weight_files = _weight_files(resolved)
    return SnapshotInfo(
        path=resolved,
        adapter=adapter,
        required_files=required_files,
        weight_files=weight_files,
        eos_token_id=eos_token_id,
    )


__all__ = [
    "COMMON_REQUIRED_FILES",
    "REQUIRED_FILES_BY_ADAPTER",
    "SnapshotInfo",
    "SnapshotValidationError",
    "resolve_eos_token_id",
    "validate_snapshot",
]
