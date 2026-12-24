"""Read-only validation of local Voxtral snapshots for the vLLM worker."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr_worker_vllm.errors import SnapshotValidationError

REQUIRED_SNAPSHOT_FILES = ("config.json", "params.json", "tekken.json")
OPTIONAL_SNAPSHOT_FILES = (
    "preprocessor_config.json",
    "generation_config.json",
)
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
ALLOWED_NON_BF16_TENSOR_NAMES = frozenset({"audio_tower.embed_positions.weight"})


@dataclass(frozen=True)
class SnapshotInfo:
    path: Path
    adapter: str
    required_files: tuple[str, ...]
    weight_files: tuple[Path, ...]
    max_position_embeddings: int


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


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_config(directory: Path) -> dict[str, Any]:
    config = _load_json(directory, "config.json")
    if not isinstance(config, dict):
        raise SnapshotValidationError("snapshot file 'config.json' must be an object")
    architectures = config.get("architectures")
    if config.get("model_type") != "voxtral" or not (
        isinstance(architectures, list)
        and "VoxtralForConditionalGeneration" in architectures
    ):
        raise SnapshotValidationError(
            "snapshot config is not a Voxtral model configuration"
        )
    declared_dtype = config.get("torch_dtype", config.get("dtype"))
    if declared_dtype is None or str(declared_dtype).lower() not in {
        "bfloat16",
        "bf16",
    }:
        raise SnapshotValidationError(
            "snapshot config must declare bfloat16 (BF16) weights"
        )
    text_config = config.get("text_config")
    if text_config is not None and not isinstance(text_config, dict):
        raise SnapshotValidationError(
            "snapshot file 'config.json' text_config must be an object"
        )
    audio_config = config.get("audio_config")
    if audio_config is not None and not isinstance(audio_config, dict):
        raise SnapshotValidationError(
            "snapshot file 'config.json' audio_config must be an object"
        )
    return config


def _validate_params(directory: Path) -> int:
    params = _load_json(directory, "params.json")
    if not isinstance(params, dict):
        raise SnapshotValidationError("snapshot file 'params.json' must be an object")
    max_position_embeddings = params.get("max_position_embeddings")
    if (
        not isinstance(max_position_embeddings, int)
        or isinstance(max_position_embeddings, bool)
        or max_position_embeddings <= 0
    ):
        raise SnapshotValidationError(
            "snapshot file 'params.json' must define a positive "
            "'max_position_embeddings'"
        )
    vocab_size = params.get("vocab_size")
    if vocab_size is not None and (
        not isinstance(vocab_size, int)
        or isinstance(vocab_size, bool)
        or vocab_size <= 0
    ):
        raise SnapshotValidationError(
            "snapshot file 'params.json' has an invalid 'vocab_size'"
        )
    return max_position_embeddings


def _validate_tekken(directory: Path) -> None:
    tekken = _load_json(directory, "tekken.json")
    if not isinstance(tekken, dict):
        raise SnapshotValidationError("snapshot file 'tekken.json' must be an object")
    vocab = tekken.get("vocab")
    if not isinstance(vocab, list) or not vocab:
        raise SnapshotValidationError(
            "snapshot file 'tekken.json' must contain a non-empty vocabulary"
        )
    config = tekken.get("config")
    if not isinstance(config, dict):
        raise SnapshotValidationError(
            "snapshot file 'tekken.json' must contain a tokenizer config object"
        )
    audio = tekken.get("audio")
    if audio is not None:
        if not isinstance(audio, dict):
            raise SnapshotValidationError(
                "snapshot file 'tekken.json' audio section must be an object"
            )
        sampling_rate = audio.get("sampling_rate")
        if sampling_rate is not None and sampling_rate != 16_000:
            raise SnapshotValidationError(
                "snapshot file 'tekken.json' must use a 16000 Hz audio sampling rate"
            )


def _validate_optional_json_artifacts(directory: Path) -> None:
    preprocessor_path = directory / "preprocessor_config.json"
    if preprocessor_path.is_file():
        preprocessor = _load_json(directory, "preprocessor_config.json")
        if not isinstance(preprocessor, dict):
            raise SnapshotValidationError(
                "snapshot file 'preprocessor_config.json' must be an object"
            )
        sampling_rate = preprocessor.get("sampling_rate")
        if sampling_rate is not None and sampling_rate != 16_000:
            raise SnapshotValidationError(
                "snapshot file 'preprocessor_config.json' must use 16000 Hz"
            )
        chunk_length = preprocessor.get("chunk_length")
        if chunk_length is not None and chunk_length != 30:
            # The reference Voxtral snapshots use 30-second audio clip chunks.
            raise SnapshotValidationError(
                "snapshot file 'preprocessor_config.json' must use 30 second chunks"
            )

    generation_path = directory / "generation_config.json"
    if generation_path.is_file():
        generation = _load_json(directory, "generation_config.json")
        if not isinstance(generation, dict):
            raise SnapshotValidationError(
                "snapshot file 'generation_config.json' must be an object"
            )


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
        (name, value) for name, value in header.items() if name != "__metadata__"
    ]
    if not tensors:
        raise SnapshotValidationError(
            f"snapshot weight file {path.name!r} contains no tensors"
        )
    data_start = 8 + header_length
    has_bf16 = False
    for name, tensor in tensors:
        if not isinstance(tensor, dict):
            raise SnapshotValidationError(
                f"snapshot weight file {path.name!r} has an invalid tensor header"
            )
        dtype = tensor.get("dtype")
        if dtype == "BF16":
            has_bf16 = True
        elif not (dtype == "F32" and name in ALLOWED_NON_BF16_TENSOR_NAMES):
            raise SnapshotValidationError(
                f"snapshot weight file {path.name!r} must contain BF16 weights"
            )
        offsets = tensor.get("data_offsets")
        if not (
            isinstance(offsets, list)
            and len(offsets) == 2
            and all(_is_int(value) for value in offsets)
        ):
            raise SnapshotValidationError(
                f"snapshot weight file {path.name!r} has invalid tensor offsets"
            )
        start, end = offsets
        if start < 0 or end < start or data_start + end > size:
            raise SnapshotValidationError(
                f"snapshot weight file {path.name!r} is truncated or has invalid offsets"
            )
    if not has_bf16:
        raise SnapshotValidationError(
            f"snapshot weight file {path.name!r} must contain BF16 weights"
        )


def _indexed_weight_files(
    directory: Path, index_name: str
) -> tuple[Path, ...] | None:
    index_path = directory / index_name
    if not index_path.is_file():
        return None
    payload = _load_json(directory, index_name)
    weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise SnapshotValidationError(
            f"snapshot weight index {index_name!r} is invalid"
        )
    shard_names: set[str] = set()
    for value in weight_map.values():
        if not isinstance(value, str) or not value:
            raise SnapshotValidationError(
                f"snapshot weight index {index_name!r} has an invalid shard entry"
            )
        if Path(value).name != value or value in {".", ".."}:
            raise SnapshotValidationError(
                f"snapshot weight index {index_name!r} contains an invalid shard path"
            )
        shard_names.add(value)
    if not shard_names:
        raise SnapshotValidationError(
            f"snapshot weight index {index_name!r} has no shards"
        )
    shards: list[Path] = []
    for shard_name in sorted(shard_names):
        shard = directory / shard_name
        if not shard.is_file():
            raise SnapshotValidationError(
                f"snapshot weight shard {shard_name!r} is missing or unreadable"
            )
        shards.append(shard)
    return tuple(shards)


def _weight_files(directory: Path) -> tuple[Path, ...]:
    consolidated = directory / "consolidated.safetensors"
    if consolidated.is_file():
        candidates: tuple[Path, ...] = (consolidated,)
    else:
        indexed = _indexed_weight_files(
            directory, "consolidated.safetensors.index.json"
        )
        if indexed is not None:
            candidates = indexed
        else:
            consolidated_shards = tuple(
                sorted(directory.glob("consolidated*.safetensors"))
            )
            if consolidated_shards:
                candidates = consolidated_shards
            else:
                direct = directory / "model.safetensors"
                if direct.is_file():
                    # Transformers prioritizes a direct model.safetensors file
                    # over a possibly stale sharded index.
                    candidates = (direct,)
                else:
                    indexed = _indexed_weight_files(
                        directory, "model.safetensors.index.json"
                    )
                    if indexed is not None:
                        candidates = indexed
                    else:
                        raise SnapshotValidationError(
                            "snapshot is missing BF16 safetensors weights "
                            "(consolidated*.safetensors, model.safetensors, or "
                            "model.safetensors.index.json)"
                        )
    for weight_file in candidates:
        _validate_safetensors_file(weight_file)
    return candidates


def validate_snapshot(snapshot_path: Path, *, adapter: str) -> SnapshotInfo:
    """Validate the read-only Voxtral snapshot required by the vLLM worker."""

    if adapter != "voxtral-vllm":
        known = "voxtral-vllm"
        raise SnapshotValidationError(
            f"unknown worker-vllm adapter {adapter!r}; known adapters: {known}"
        )
    try:
        resolved = snapshot_path.resolve(strict=True)
    except OSError:
        raise SnapshotValidationError(
            "model snapshot directory does not exist or cannot be resolved"
        ) from None
    if not resolved.is_dir():
        raise SnapshotValidationError("model snapshot path is not a directory")

    for name in REQUIRED_SNAPSHOT_FILES:
        _read_bytes(resolved, name)
    _validate_config(resolved)
    max_position_embeddings = _validate_params(resolved)
    _validate_tekken(resolved)
    _validate_optional_json_artifacts(resolved)
    weight_files = _weight_files(resolved)
    return SnapshotInfo(
        path=resolved,
        adapter=adapter,
        required_files=REQUIRED_SNAPSHOT_FILES,
        weight_files=weight_files,
        max_position_embeddings=max_position_embeddings,
    )


__all__ = [
    "ALLOWED_NON_BF16_TENSOR_NAMES",
    "OPTIONAL_SNAPSHOT_FILES",
    "REQUIRED_SNAPSHOT_FILES",
    "SnapshotInfo",
    "SnapshotValidationError",
    "validate_snapshot",
]
