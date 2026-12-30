"""Read-only offline model snapshot discovery and validation.

This module intentionally depends only on the Python standard library and the
stdlib-only shared modules (manifest, capabilities, languages) so it can also
be carried in the offline preflight bundle. It never downloads files, imports
model code, or mutates snapshot directories.
"""

from __future__ import annotations

import json
import re
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from asr_gateway.capabilities import default_capabilities, tasks_for_capabilities
from asr_gateway.languages import canonicalize_languages
from asr_gateway.manifest import ADAPTERS, MODEL_ID_PATTERN

MAX_SAFETENSORS_HEADER_BYTES = 100_000_000
SAMPLE_RATE = 16_000
END_OF_TURN_TOKEN = "<|im_end|>"

QWEN_COMMON_REQUIRED_FILES = (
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
QWEN_REQUIRED_FILES_BY_ADAPTER: dict[str, tuple[str, ...]] = {
    "fihria": QWEN_COMMON_REQUIRED_FILES,
    "moulsot": (*QWEN_COMMON_REQUIRED_FILES, "added_tokens.json"),
}
VLLM_REQUIRED_FILES = ("config.json", "params.json", "tekken.json")
VLLM_OPTIONAL_FILES = ("preprocessor_config.json", "generation_config.json")
VLLM_F32_TENSOR_NAMES = frozenset({"audio_tower.embed_positions.weight"})
GENERIC_REQUIRED_ANY_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
)
GENERIC_KNOWN_JSON_FILES = (
    "config.json",
    "generation_config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "processor_config.json",
    "preprocessor_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "added_tokens.json",
    "chat_template.json",
)
ARCHITECTURE_FAMILIES: dict[str, tuple[str, frozenset[str]]] = {
    "WhisperForConditionalGeneration": ("seq2seq", frozenset({"whisper"})),
    "Speech2TextForConditionalGeneration": (
        "seq2seq",
        frozenset({"speech_to_text"}),
    ),
    "Wav2Vec2ForCTC": ("ctc", frozenset({"wav2vec2"})),
    "Wav2Vec2ConformerForCTC": ("ctc", frozenset({"wav2vec2-conformer"})),
    "HubertForCTC": ("ctc", frozenset({"hubert"})),
    "WavLMForCTC": ("ctc", frozenset({"wavlm"})),
    "UniSpeechForCTC": ("ctc", frozenset({"unispeech"})),
}

ADAPTER_LANGUAGES: dict[str, list[str]] = {
    "fihria": ["ar", "ary"],
    "moulsot": ["ar", "ary"],
    "voxtral-vllm": ["en", "es", "fr", "pt", "hi", "de", "nl", "it"],
    "voxtral-realtime": [
        "en",
        "fr",
        "es",
        "de",
        "ru",
        "zh",
        "ja",
        "it",
        "pt",
        "nl",
        "ar",
        "hi",
        "ko",
    ],
    "hf-generic": [],
}
ADAPTER_GPU_UTILIZATION: dict[str, float] = {
    "fihria": 0.20,
    "moulsot": 0.20,
    "voxtral-vllm": 0.25,
    "voxtral-realtime": 0.30,
    "hf-generic": 0.20,
}

_LANG_TOKEN_PATTERN = re.compile(r"^<\|([a-z]{2,3})\|>$")


class _InvalidSnapshot(Exception):
    def __init__(self, code: str, message: str, *, file: str | None = None) -> None:
        super().__init__(message)
        self.issue = ValidationIssue(code=code, message=message, file=file)


@dataclass(frozen=True)
class ValidationIssue:
    code: str
    message: str
    file: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "file": self.file}


@dataclass
class SnapshotScan:
    name: str
    path: Path
    model_id: str | None
    status: str
    adapter: str | None = None
    runtime: str | None = None
    dtype: str | None = None
    weight_files: list[str] = field(default_factory=list)
    languages: list[str] = field(default_factory=list)
    capabilities: dict[str, Any] = field(default_factory=dict)
    tasks: list[str] = field(default_factory=list)
    adapter_options: dict[str, Any] = field(default_factory=dict)
    errors: tuple[ValidationIssue, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "path": str(self.path),
            "model_id": self.model_id,
            "status": self.status,
            "adapter": self.adapter,
            "runtime": self.runtime,
            "dtype": self.dtype,
            "weight_files": list(self.weight_files),
            "languages": list(self.languages),
            "capabilities": dict(self.capabilities),
            "tasks": list(self.tasks),
            "adapter_options": dict(self.adapter_options),
            "errors": [issue.to_dict() for issue in self.errors],
            "validation_errors": [issue.to_dict() for issue in self.errors],
        }


@dataclass
class DiscoveryScan:
    models_dir: Path
    scanned_at: float
    snapshots: list[SnapshotScan] = field(default_factory=list)
    directory_error: ValidationIssue | None = None

    @property
    def summary(self) -> dict[str, int]:
        valid = sum(1 for entry in self.snapshots if entry.status == "valid")
        invalid = sum(1 for entry in self.snapshots if entry.status == "invalid")
        return {"total": len(self.snapshots), "valid": valid, "invalid": invalid}

    def to_dict(self) -> dict[str, Any]:
        return {
            "models_dir": str(self.models_dir),
            "scanned_at": self.scanned_at,
            "directory_error": (
                self.directory_error.to_dict()
                if self.directory_error is not None
                else None
            ),
            "snapshots": [entry.to_dict() for entry in self.snapshots],
            "discovered": [entry.to_dict() for entry in self.snapshots],
            "summary": self.summary,
        }


def _issue(
    code: str, message: str, *, file: str | None = None
) -> _InvalidSnapshot:
    return _InvalidSnapshot(code, message, file=file)


def _resolve_inside(root: Path, name: str, *, file: str | None = None) -> Path:
    label = file or name
    if (
        not name
        or Path(name).name != name
        or name in {".", ".."}
        or "/" in name
        or "\\" in name
    ):
        raise _issue(
            "invalid_file_path",
            f"snapshot path {name!r} must be a simple file name inside the snapshot",
            file=label,
        )
    candidate = root / name
    try:
        if not candidate.exists():
            raise _issue(
                "missing_file",
                f"snapshot file {name!r} is missing or not a regular readable file",
                file=name,
            )
        resolved = candidate.resolve(strict=True)
    except _InvalidSnapshot:
        raise
    except OSError:
        raise _issue(
            "missing_file",
            f"snapshot file {name!r} is missing or not a regular readable file",
            file=name,
        ) from None
    if not resolved.is_relative_to(root):
        raise _issue(
            "path_escape",
            f"snapshot file {name!r} resolves outside the snapshot directory",
            file=name,
        )
    if not resolved.is_file():
        raise _issue(
            "missing_file",
            f"snapshot file {name!r} is missing or not a regular readable file",
            file=name,
        )
    return resolved


def _file_exists(root: Path, name: str) -> bool:
    candidate = root / name
    if "/" in name or "\\" in name or Path(name).name != name:
        return False
    try:
        return candidate.exists()
    except OSError:
        return False


def _read_bytes(root: Path, name: str) -> bytes:
    target = _resolve_inside(root, name)
    try:
        return target.read_bytes()
    except OSError:
        raise _issue(
            "unreadable_file",
            f"snapshot file {name!r} could not be read",
            file=name,
        ) from None


def _load_json(root: Path, name: str) -> Any:
    raw = _read_bytes(root, name)
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise _issue(
            "invalid_json",
            f"snapshot file {name!r} is not valid JSON",
            file=name,
        ) from None


def _load_json_object(root: Path, name: str) -> dict[str, Any]:
    payload = _load_json(root, name)
    if not isinstance(payload, dict):
        raise _issue(
            "invalid_json",
            f"snapshot file {name!r} must be a JSON object",
            file=name,
        )
    return payload


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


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


def _declares_bf16(config: dict[str, Any]) -> bool:
    declared = config.get("dtype", config.get("torch_dtype"))
    return declared is not None and str(declared).lower() in {"bfloat16", "bf16"}


def _validate_safetensors_file(
    root: Path,
    name: str,
    *,
    allowed_dtypes: frozenset[str],
    f32_exceptions: frozenset[str] = frozenset(),
    require_bf16: bool = False,
) -> None:
    try:
        target = _resolve_inside(root, name)
        size = target.stat().st_size
        with target.open("rb") as handle:
            prefix = handle.read(8)
            if len(prefix) != 8:
                raise _issue(
                    "invalid_weights",
                    f"snapshot weight file {name!r} is too small",
                    file=name,
                )
            header_length = struct.unpack("<Q", prefix)[0]
            if (
                header_length == 0
                or header_length > MAX_SAFETENSORS_HEADER_BYTES
                or 8 + header_length > size
            ):
                raise _issue(
                    "invalid_weights",
                    f"snapshot weight file {name!r} has an invalid header length",
                    file=name,
                )
            header_raw = handle.read(header_length)
    except _InvalidSnapshot:
        raise
    except OSError:
        raise _issue(
            "invalid_weights",
            f"snapshot weight file {name!r} could not be read",
            file=name,
        ) from None

    try:
        header = json.loads(header_raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise _issue(
            "invalid_weights",
            f"snapshot weight file {name!r} has an invalid safetensors header",
            file=name,
        ) from None
    if not isinstance(header, dict):
        raise _issue(
            "invalid_weights",
            f"snapshot weight file {name!r} has an invalid safetensors header",
            file=name,
        )
    tensors = [
        (tensor_name, value)
        for tensor_name, value in header.items()
        if tensor_name != "__metadata__"
    ]
    if not tensors:
        raise _issue(
            "invalid_weights",
            f"snapshot weight file {name!r} contains no tensors",
            file=name,
        )
    data_start = 8 + header_length
    has_bf16 = False
    expected = ", ".join(sorted(allowed_dtypes))
    for tensor_name, tensor in tensors:
        if not isinstance(tensor, dict):
            raise _issue(
                "invalid_weights",
                f"snapshot weight file {name!r} has an invalid tensor header",
                file=name,
            )
        dtype = tensor.get("dtype")
        if dtype == "F32" and tensor_name in f32_exceptions:
            pass
        elif dtype in allowed_dtypes:
            if dtype == "BF16":
                has_bf16 = True
        else:
            raise _issue(
                "invalid_weights",
                f"snapshot weight file {name!r} must contain {expected} weights, "
                f"found {dtype!r}",
                file=name,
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
            raise _issue(
                "invalid_weights",
                f"snapshot weight file {name!r} has invalid tensor offsets",
                file=name,
            )
        start, end = offsets
        if start < 0 or end < start or data_start + end > size:
            raise _issue(
                "invalid_weights",
                f"snapshot weight file {name!r} is truncated or has invalid offsets",
                file=name,
            )
    if require_bf16 and not has_bf16:
        raise _issue(
            "invalid_weights",
            f"snapshot weight file {name!r} must contain BF16 weights",
            file=name,
        )


def _indexed_weight_files(root: Path, index_name: str) -> list[str]:
    payload = _load_json(root, index_name)
    weight_map = payload.get("weight_map") if isinstance(payload, dict) else None
    if not isinstance(weight_map, dict) or not weight_map:
        raise _issue(
            "invalid_weight_index",
            f"snapshot weight index {index_name!r} is invalid",
            file=index_name,
        )
    shard_names: set[str] = set()
    for value in weight_map.values():
        if not isinstance(value, str) or not value:
            raise _issue(
                "invalid_weight_index",
                f"snapshot weight index {index_name!r} has an invalid shard entry",
                file=index_name,
            )
        if (
            Path(value).name != value
            or value in {".", ".."}
            or "/" in value
            or "\\" in value
        ):
            raise _issue(
                "invalid_weight_index",
                f"snapshot weight index {index_name!r} contains an invalid shard path",
                file=index_name,
            )
        shard_names.add(value)
    if not shard_names:
        raise _issue(
            "invalid_weight_index",
            f"snapshot weight index {index_name!r} has no shards",
            file=index_name,
        )
    shards: list[str] = []
    for shard_name in sorted(shard_names):
        try:
            _resolve_inside(root, shard_name)
        except _InvalidSnapshot as exc:
            if exc.issue.code == "missing_file":
                raise _issue(
                    "missing_shard",
                    f"snapshot weight shard {shard_name!r} is missing or unreadable",
                    file=shard_name,
                ) from None
            raise
        shards.append(shard_name)
    return shards


def _standard_weight_files(root: Path) -> list[str]:
    if _file_exists(root, "model.safetensors"):
        names = ["model.safetensors"]
    elif _file_exists(root, "model.safetensors.index.json"):
        names = _indexed_weight_files(root, "model.safetensors.index.json")
    else:
        raise _issue(
            "missing_weights",
            "snapshot is missing safetensors weights "
            "(model.safetensors or model.safetensors.index.json)",
            file="model.safetensors",
        )
    return names


def _vllm_weight_files(root: Path) -> list[str]:
    if _file_exists(root, "consolidated.safetensors"):
        names = ["consolidated.safetensors"]
    elif _file_exists(root, "consolidated.safetensors.index.json"):
        names = _indexed_weight_files(root, "consolidated.safetensors.index.json")
    else:
        try:
            consolidated_shards = sorted(
                child.name
                for child in root.iterdir()
                if child.name.startswith("consolidated")
                and child.name.endswith(".safetensors")
            )
        except OSError:
            consolidated_shards = []
        if consolidated_shards:
            names = consolidated_shards
        elif _file_exists(root, "model.safetensors"):
            names = ["model.safetensors"]
        elif _file_exists(root, "model.safetensors.index.json"):
            names = _indexed_weight_files(root, "model.safetensors.index.json")
        else:
            raise _issue(
                "missing_weights",
                "snapshot is missing BF16 safetensors weights "
                "(consolidated*.safetensors, model.safetensors, or "
                "model.safetensors.index.json)",
                file="consolidated.safetensors",
            )
    return names


def _qwen_token_maps(
    root: Path, artifacts: dict[str, dict[str, Any]]
) -> list[dict[str, int]]:
    maps: list[dict[str, int]] = []

    def token_from_entry(entry: Any) -> str | None:
        if isinstance(entry, str):
            return entry
        if isinstance(entry, dict):
            content = entry.get("content")
            if isinstance(content, str):
                return content
        return None

    tokenizer_config = artifacts["tokenizer_config.json"]
    added_decoder = tokenizer_config.get("added_tokens_decoder")
    if isinstance(added_decoder, dict):
        tokens: dict[str, int] = {}
        for raw_id, entry in added_decoder.items():
            token = token_from_entry(entry)
            if token is None:
                continue
            try:
                tokens[token] = int(raw_id)
            except (TypeError, ValueError):
                continue
        if tokens:
            maps.append(tokens)

    tokenizer = artifacts["tokenizer.json"]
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
    if isinstance(model, dict) and isinstance(model.get("vocab"), dict):
        vocab_map = {
            token: token_id
            for token, token_id in model["vocab"].items()
            if isinstance(token, str)
            and isinstance(token_id, int)
            and not isinstance(token_id, bool)
        }
        if vocab_map:
            maps.append(vocab_map)

    if _file_exists(root, "added_tokens.json"):
        added = artifacts.get("added_tokens.json")
        if isinstance(added, dict):
            tokens = {
                token: token_id
                for token, token_id in added.items()
                if isinstance(token, str)
                and isinstance(token_id, int)
                and not isinstance(token_id, bool)
            }
            if tokens:
                maps.append(tokens)

    vocab = artifacts.get("vocab.json")
    if isinstance(vocab, dict):
        tokens = {
            token: token_id
            for token, token_id in vocab.items()
            if isinstance(token, str)
            and isinstance(token_id, int)
            and not isinstance(token_id, bool)
        }
        if tokens:
            maps.append(tokens)
    return maps


def _find_token_id(maps: list[dict[str, int]], token: str) -> int | None:
    for mapping in maps:
        token_id = mapping.get(token)
        if token_id is not None and token_id >= 0:
            return token_id
    return None


def _validate_qwen(
    root: Path, *, name: str, adapter: str, config: dict[str, Any]
) -> SnapshotScan:
    required = QWEN_REQUIRED_FILES_BY_ADAPTER[adapter]
    for file_name in required:
        _resolve_inside(root, file_name)
    artifacts: dict[str, dict[str, Any]] = {}
    for file_name in required:
        if file_name.endswith(".json"):
            artifacts[file_name] = _load_json_object(root, file_name)
    if _file_exists(root, "added_tokens.json"):
        artifacts["added_tokens.json"] = _load_json_object(root, "added_tokens.json")

    if not isinstance(artifacts["chat_template.json"].get("chat_template"), str):
        raise _issue(
            "invalid_snapshot",
            "snapshot file 'chat_template.json' must define chat_template",
            file="chat_template.json",
        )
    if not isinstance(artifacts["tokenizer.json"].get("model"), dict):
        raise _issue(
            "invalid_snapshot",
            "snapshot file 'tokenizer.json' must define a tokenizer model",
            file="tokenizer.json",
        )
    if not artifacts["vocab.json"]:
        raise _issue(
            "invalid_snapshot",
            "snapshot file 'vocab.json' must not be empty",
            file="vocab.json",
        )
    if not _read_bytes(root, "merges.txt").strip():
        raise _issue(
            "invalid_snapshot",
            "snapshot file 'merges.txt' is empty",
            file="merges.txt",
        )
    architectures = config.get("architectures")
    if config.get("model_type") != "qwen3_asr" or not (
        isinstance(architectures, list)
        and "Qwen3ASRForConditionalGeneration" in architectures
    ):
        raise _issue(
            "invalid_config",
            "snapshot config is not a Qwen3 ASR model configuration",
            file="config.json",
        )
    if not _declares_bf16(config):
        raise _issue(
            "invalid_dtype",
            "snapshot config must declare bfloat16 (BF16) weights",
            file="config.json",
        )

    maps = _qwen_token_maps(root, artifacts)
    tokenizer_config = artifacts["tokenizer_config.json"]
    eos_entry = tokenizer_config.get("eos_token")
    eos_token = (
        eos_entry
        if isinstance(eos_entry, str)
        else (
            eos_entry.get("content")
            if isinstance(eos_entry, dict)
            and isinstance(eos_entry.get("content"), str)
            else None
        )
    )
    resolved_eos = _find_token_id(maps, eos_token) if eos_token is not None else None
    if resolved_eos is None:
        resolved_eos = _find_token_id(maps, END_OF_TURN_TOKEN)
    if resolved_eos is None:
        configured = _first_int(tokenizer_config.get("eos_token_id"))
        if configured is None:
            configured = _first_int(config.get("eos_token_id"))
        if configured is not None and configured >= 0:
            resolved_eos = configured
    if resolved_eos is None:
        raise _issue(
            "invalid_tokenizer",
            "snapshot tokenizer does not define an end-of-turn EOS token id",
            file="tokenizer_config.json",
        )

    weight_files = _standard_weight_files(root)
    for weight_file in weight_files:
        _validate_safetensors_file(
            root,
            weight_file,
            allowed_dtypes=frozenset({"BF16"}),
            require_bf16=True,
        )
    capabilities = default_capabilities()
    return SnapshotScan(
        name=name,
        path=root,
        model_id=name,
        status="valid",
        adapter=adapter,
        runtime=ADAPTERS[adapter].runtime,
        dtype="bfloat16",
        weight_files=weight_files,
        languages=list(ADAPTER_LANGUAGES[adapter]),
        capabilities=capabilities,
        tasks=tasks_for_capabilities(capabilities),
    )


def _validate_vllm(root: Path, *, name: str, config: dict[str, Any]) -> SnapshotScan:
    for file_name in VLLM_REQUIRED_FILES:
        _resolve_inside(root, file_name)
    artifacts = {
        file_name: _load_json_object(root, file_name)
        for file_name in VLLM_REQUIRED_FILES
    }
    config = artifacts["config.json"]
    architectures = config.get("architectures")
    if config.get("model_type") != "voxtral" or not (
        isinstance(architectures, list)
        and "VoxtralForConditionalGeneration" in architectures
    ):
        raise _issue(
            "invalid_config",
            "snapshot config is not a Voxtral model configuration",
            file="config.json",
        )
    if not _declares_bf16(config):
        raise _issue(
            "invalid_dtype",
            "snapshot config must declare bfloat16 (BF16) weights",
            file="config.json",
        )
    for section in ("text_config", "audio_config"):
        value = config.get(section)
        if value is not None and not isinstance(value, dict):
            raise _issue(
                "invalid_config",
                f"snapshot file 'config.json' {section} must be an object",
                file="config.json",
            )

    params = artifacts["params.json"]
    max_positions = params.get("max_position_embeddings")
    if not _positive_int(max_positions):
        raise _issue(
            "invalid_config",
            "snapshot file 'params.json' must define a positive "
            "'max_position_embeddings'",
            file="params.json",
        )
    vocab_size = params.get("vocab_size")
    if vocab_size is not None and not _positive_int(vocab_size):
        raise _issue(
            "invalid_config",
            "snapshot file 'params.json' has an invalid 'vocab_size'",
            file="params.json",
        )

    tekken = artifacts["tekken.json"]
    vocab = tekken.get("vocab")
    if not isinstance(vocab, list) or not vocab:
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'tekken.json' must contain a non-empty vocabulary",
            file="tekken.json",
        )
    if not isinstance(tekken.get("config"), dict):
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'tekken.json' must contain a tokenizer config object",
            file="tekken.json",
        )
    audio = tekken.get("audio")
    if audio is not None:
        if not isinstance(audio, dict):
            raise _issue(
                "invalid_tokenizer",
                "snapshot file 'tekken.json' audio section must be an object",
                file="tekken.json",
            )
        sampling_rate = audio.get("sampling_rate")
        if sampling_rate is not None and (
            sampling_rate != SAMPLE_RATE or isinstance(sampling_rate, bool)
        ):
            raise _issue(
                "invalid_tokenizer",
                "snapshot file 'tekken.json' must use a 16000 Hz audio sampling rate",
                file="tekken.json",
            )

    if _file_exists(root, "preprocessor_config.json"):
        preprocessor = _load_json_object(root, "preprocessor_config.json")
        sampling_rate = preprocessor.get("sampling_rate")
        if sampling_rate is not None and (
            sampling_rate != SAMPLE_RATE or isinstance(sampling_rate, bool)
        ):
            raise _issue(
                "invalid_config",
                "snapshot file 'preprocessor_config.json' must use 16000 Hz",
                file="preprocessor_config.json",
            )
        chunk_length = preprocessor.get("chunk_length")
        if chunk_length is not None and (
            chunk_length != 30 or isinstance(chunk_length, bool)
        ):
            raise _issue(
                "invalid_config",
                "snapshot file 'preprocessor_config.json' must use 30 second chunks",
                file="preprocessor_config.json",
            )
    if _file_exists(root, "generation_config.json"):
        _load_json_object(root, "generation_config.json")

    weight_files = _vllm_weight_files(root)
    for weight_file in weight_files:
        _validate_safetensors_file(
            root,
            weight_file,
            allowed_dtypes=frozenset({"BF16"}),
            f32_exceptions=VLLM_F32_TENSOR_NAMES,
            require_bf16=True,
        )
    capabilities = default_capabilities()
    return SnapshotScan(
        name=name,
        path=root,
        model_id=name,
        status="valid",
        adapter="voxtral-vllm",
        runtime=ADAPTERS["voxtral-vllm"].runtime,
        dtype="bfloat16",
        weight_files=weight_files,
        languages=list(ADAPTER_LANGUAGES["voxtral-vllm"]),
        capabilities=capabilities,
        tasks=tasks_for_capabilities(capabilities),
    )


def _reject_auto_map(
    artifacts: dict[str, dict[str, Any]], *, allow_local: bool = False
) -> None:
    for file_name, payload in artifacts.items():
        if "auto_map" not in payload:
            continue
        if allow_local:
            continue
        raise _issue(
            "untrusted_custom_code",
            f"snapshot file {file_name!r} declares custom code via auto_map; "
            "remote code is never fetched. Audited local custom code requires "
            "manual manifest configuration with adapter_options trust_local_code = true",
            file=file_name,
        )


def _validate_realtime(
    root: Path, *, name: str, config: dict[str, Any]
) -> SnapshotScan:
    for file_name in VLLM_REQUIRED_FILES:
        _resolve_inside(root, file_name)
    config = _load_json_object(root, "config.json")
    params = _load_json_object(root, "params.json")
    tekken = _load_json_object(root, "tekken.json")
    generation_config: dict[str, Any] | None = None
    processor_config: dict[str, Any] | None = None
    if _file_exists(root, "generation_config.json"):
        generation_config = _load_json_object(root, "generation_config.json")
    if _file_exists(root, "processor_config.json"):
        processor_config = _load_json_object(root, "processor_config.json")
    artifacts = {"config.json": config}
    if generation_config is not None:
        artifacts["generation_config.json"] = generation_config
    if processor_config is not None:
        artifacts["processor_config.json"] = processor_config
    _reject_auto_map(artifacts)

    model_type = config.get("model_type")
    architectures = config.get("architectures")
    if (
        model_type != "voxtral_realtime"
        or not isinstance(architectures, list)
        or "VoxtralRealtimeForConditionalGeneration" not in architectures
    ):
        raise _issue(
            "invalid_config",
            "snapshot config is not a Voxtral Realtime model configuration "
            "(expected model_type 'voxtral_realtime' and architecture "
            "'VoxtralRealtimeForConditionalGeneration')",
            file="config.json",
        )
    if not all(isinstance(item, str) for item in architectures):
        raise _issue(
            "invalid_config",
            "snapshot file 'config.json' architectures must contain strings",
            file="config.json",
        )
    if not _declares_bf16(config):
        raise _issue(
            "invalid_dtype",
            "snapshot config must declare bfloat16 (BF16) weights",
            file="config.json",
        )
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        raise _issue(
            "invalid_config",
            "snapshot file 'config.json' must contain a text_config object",
            file="config.json",
        )
    if not isinstance(config.get("audio_config"), dict):
        raise _issue(
            "invalid_config",
            "snapshot file 'config.json' must contain an audio_config object",
            file="config.json",
        )
    if "vocab_size" in text_config and not _positive_int(text_config["vocab_size"]):
        raise _issue(
            "invalid_config",
            "snapshot file 'config.json' text_config.vocab_size must be a positive integer",
            file="config.json",
        )

    if not _positive_int(params.get("vocab_size")):
        raise _issue(
            "invalid_config",
            "snapshot file 'params.json' must declare a positive integer vocab_size",
            file="params.json",
        )
    max_length = params.get("model_max_length", params.get("max_model_length"))
    if not _positive_int(max_length):
        raise _issue(
            "invalid_config",
            "snapshot file 'params.json' must declare a positive integer "
            "model_max_length",
            file="params.json",
        )

    vocab = tekken.get("vocab")
    if not isinstance(vocab, list) or not vocab:
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'tekken.json' must contain a non-empty vocab list",
            file="tekken.json",
        )
    if not isinstance(tekken.get("config"), dict):
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'tekken.json' must contain a config object",
            file="tekken.json",
        )
    special_tokens = tekken.get("special_tokens")
    if special_tokens is not None and not isinstance(special_tokens, list):
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'tekken.json' special_tokens must be a list",
            file="tekken.json",
        )
    audio = tekken.get("audio")
    if not isinstance(audio, dict):
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'tekken.json' must contain an audio object",
            file="tekken.json",
        )
    sampling_rate = audio.get("sampling_rate")
    if sampling_rate != SAMPLE_RATE or isinstance(sampling_rate, bool):
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'tekken.json' audio.sampling_rate must be 16000",
            file="tekken.json",
        )
    encoding = audio.get("audio_encoding_config")
    if encoding is not None:
        if not isinstance(encoding, dict):
            raise _issue(
                "invalid_tokenizer",
                "snapshot file 'tekken.json' audio.audio_encoding_config must be an object",
                file="tekken.json",
            )
        expected_encoding = {
            "num_mel_bins": 128,
            "hop_length": 160,
            "window_size": 400,
        }
        for key, value in expected_encoding.items():
            if key in encoding and (
                encoding[key] != value or isinstance(encoding[key], bool)
            ):
                raise _issue(
                    "invalid_tokenizer",
                    f"snapshot file 'tekken.json' audio_encoding_config.{key} "
                    f"must be {value}",
                    file="tekken.json",
                )

    if processor_config is not None:
        if processor_config.get("processor_class") != "VoxtralRealtimeProcessor":
            raise _issue(
                "invalid_config",
                "snapshot file 'processor_config.json' must declare "
                "processor_class 'VoxtralRealtimeProcessor'",
                file="processor_config.json",
            )
        feature_extractor = processor_config.get("feature_extractor")
        if not isinstance(feature_extractor, dict):
            raise _issue(
                "invalid_config",
                "snapshot file 'processor_config.json' must define a "
                "feature_extractor object",
                file="processor_config.json",
            )
        for key, expected_value in {
            "sampling_rate": 16_000,
            "feature_size": 128,
            "hop_length": 160,
            "win_length": 400,
        }.items():
            actual = feature_extractor.get(key)
            if actual != expected_value or isinstance(actual, bool):
                raise _issue(
                    "invalid_config",
                    f"snapshot file 'processor_config.json' feature_extractor "
                    f"{key!r} must be {expected_value}, found {actual!r}",
                    file="processor_config.json",
                )

    weight_files = _standard_weight_files(root)
    for weight_file in weight_files:
        _validate_safetensors_file(
            root,
            weight_file,
            allowed_dtypes=frozenset({"BF16"}),
            require_bf16=True,
        )
    capabilities = default_capabilities()
    return SnapshotScan(
        name=name,
        path=root,
        model_id=name,
        status="valid",
        adapter="voxtral-realtime",
        runtime=ADAPTERS["voxtral-realtime"].runtime,
        dtype="bfloat16",
        weight_files=weight_files,
        languages=list(ADAPTER_LANGUAGES["voxtral-realtime"]),
        capabilities=capabilities,
        tasks=tasks_for_capabilities(capabilities),
    )


def _generic_languages(config: dict[str, Any]) -> list[str]:
    languages: list[str] = []
    raw = config.get("languages")
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, str):
                languages.append(item)
    elif isinstance(config.get("language"), str):
        languages.append(config["language"])
    lang_to_id = config.get("lang_to_id")
    if not languages and isinstance(lang_to_id, dict):
        for key in lang_to_id:
            if not isinstance(key, str):
                continue
            match = _LANG_TOKEN_PATTERN.match(key.strip().lower())
            if match is not None:
                languages.append(match.group(1))
    try:
        return canonicalize_languages(languages)
    except ValueError:
        return []


def _validate_generic(
    root: Path, *, name: str, config: dict[str, Any]
) -> SnapshotScan:
    _resolve_inside(root, "config.json")
    if not any(_file_exists(root, name) for name in GENERIC_REQUIRED_ANY_FILES):
        raise _issue(
            "missing_file",
            "snapshot is missing tokenizer/processor configuration; expected "
            f"at least one of: {', '.join(GENERIC_REQUIRED_ANY_FILES)}",
            file=GENERIC_REQUIRED_ANY_FILES[0],
        )
    artifacts: dict[str, dict[str, Any]] = {}
    for file_name in GENERIC_KNOWN_JSON_FILES:
        if _file_exists(root, file_name):
            artifacts[file_name] = _load_json_object(root, file_name)
    config = artifacts["config.json"]
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or not architectures:
        raise _issue(
            "invalid_config",
            "snapshot file 'config.json' must declare a non-empty architectures list",
            file="config.json",
        )
    if not all(isinstance(item, str) for item in architectures):
        raise _issue(
            "invalid_config",
            "snapshot file 'config.json' architectures must contain strings",
            file="config.json",
        )
    unsupported = [
        item for item in architectures if item not in ARCHITECTURE_FAMILIES
    ]
    if unsupported:
        raise _issue(
            "unsupported_model",
            "unsupported hf-generic model architecture(s): "
            + ", ".join(repr(item) for item in unsupported),
            file="config.json",
        )
    architecture = architectures[0]
    _task, model_types = ARCHITECTURE_FAMILIES[architecture]
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise _issue(
            "invalid_config",
            "snapshot file 'config.json' must declare a non-empty model_type",
            file="config.json",
        )
    if model_type not in model_types:
        expected = ", ".join(sorted(model_types))
        raise _issue(
            "invalid_config",
            f"snapshot config model_type {model_type!r} does not match "
            f"architecture {architecture!r} (expected one of: {expected})",
            file="config.json",
        )
    _reject_auto_map(artifacts)

    tokenizer = artifacts.get("tokenizer.json")
    if tokenizer is not None and not isinstance(tokenizer.get("model"), dict):
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'tokenizer.json' must define a tokenizer model",
            file="tokenizer.json",
        )
    vocab = artifacts.get("vocab.json")
    if vocab is not None and not vocab:
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'vocab.json' must not be empty",
            file="vocab.json",
        )
    if _file_exists(root, "merges.txt") and not _read_bytes(root, "merges.txt").strip():
        raise _issue(
            "invalid_tokenizer",
            "snapshot file 'merges.txt' is empty",
            file="merges.txt",
        )
    for file_name in ("processor_config.json", "preprocessor_config.json"):
        payload = artifacts.get(file_name)
        if payload is None:
            continue
        sampling_rate = payload.get("sampling_rate")
        if sampling_rate is not None and (
            sampling_rate != SAMPLE_RATE or isinstance(sampling_rate, bool)
        ):
            raise _issue(
                "invalid_config",
                f"snapshot file {file_name!r} sampling_rate must be 16000",
                file=file_name,
            )
        feature_extractor = payload.get("feature_extractor")
        if feature_extractor is not None:
            if not isinstance(feature_extractor, dict):
                raise _issue(
                    "invalid_config",
                    f"snapshot file {file_name!r} feature_extractor must be an object",
                    file=file_name,
                )
            nested_rate = feature_extractor.get("sampling_rate")
            if nested_rate is not None and (
                nested_rate != SAMPLE_RATE or isinstance(nested_rate, bool)
            ):
                raise _issue(
                    "invalid_config",
                    f"snapshot file {file_name!r} feature_extractor.sampling_rate "
                    "must be 16000",
                    file=file_name,
                )

    weight_files = _standard_weight_files(root)
    for weight_file in weight_files:
        _validate_safetensors_file(
            root,
            weight_file,
            allowed_dtypes=frozenset({"BF16", "F16", "F32"}),
        )
    declared_dtype = config.get("dtype", config.get("torch_dtype"))
    capabilities = default_capabilities()
    return SnapshotScan(
        name=name,
        path=root,
        model_id=name,
        status="valid",
        adapter="hf-generic",
        runtime=ADAPTERS["hf-generic"].runtime,
        dtype=str(declared_dtype).lower() if declared_dtype is not None else None,
        weight_files=weight_files,
        languages=_generic_languages(config),
        capabilities=capabilities,
        tasks=tasks_for_capabilities(capabilities),
    )


def _detect_family(config: dict[str, Any]) -> str:
    model_type = config.get("model_type")
    raw_architectures = config.get("architectures")
    architectures = (
        {item for item in raw_architectures if isinstance(item, str)}
        if isinstance(raw_architectures, list)
        else set()
    )
    candidates: set[str] = set()
    if model_type == "qwen3_asr" or "Qwen3ASRForConditionalGeneration" in architectures:
        candidates.add("qwen3_asr")
    if model_type == "voxtral" or "VoxtralForConditionalGeneration" in architectures:
        candidates.add("voxtral-vllm")
    if (
        model_type == "voxtral_realtime"
        or "VoxtralRealtimeForConditionalGeneration" in architectures
    ):
        candidates.add("voxtral-realtime")
    if any(item in ARCHITECTURE_FAMILIES for item in architectures):
        candidates.add("hf-generic")
    if len(candidates) > 1:
        raise _issue(
            "ambiguous_adapter",
            "snapshot configuration matches multiple adapters: "
            + ", ".join(sorted(candidates)),
            file="config.json",
        )
    if not candidates:
        raise _issue(
            "unsupported_model",
            "snapshot configuration does not match a supported model family "
            f"(model_type={model_type!r}, architectures={sorted(architectures)!r})",
            file="config.json",
        )
    return next(iter(candidates))


def _detect_qwen_adapter(root: Path, *, name: str, config: dict[str, Any]) -> str:
    hints = [name.lower()]
    for key in ("_name_or_path", "name_or_path"):
        value = config.get(key)
        if isinstance(value, str):
            hints.append(value.lower())
    joined = " ".join(hints)
    has_moulsot = "moulsot" in joined
    has_fihria = "fihria" in joined or "fihr" in joined
    if has_moulsot and has_fihria:
        raise _issue(
            "ambiguous_adapter",
            "snapshot name hints at both 'fihria' and 'moulsot' adapters",
            file="config.json",
        )
    if has_moulsot:
        return "moulsot"
    if has_fihria:
        return "fihria"
    if _file_exists(root, "added_tokens.json"):
        return "moulsot"
    return "fihria"


def _validate_snapshot(
    root: Path, *, name: str, model_id: str
) -> SnapshotScan:
    config = _load_json_object(root, "config.json")
    family = _detect_family(config)
    if family == "qwen3_asr":
        adapter = _detect_qwen_adapter(root, name=name, config=config)
        result = _validate_qwen(root, name=name, adapter=adapter, config=config)
    elif family == "voxtral-vllm":
        result = _validate_vllm(root, name=name, config=config)
    elif family == "voxtral-realtime":
        result = _validate_realtime(root, name=name, config=config)
    else:
        result = _validate_generic(root, name=name, config=config)
    result.model_id = model_id
    return result


def _scan_child(root: Path, child: Path, *, now: float) -> SnapshotScan:
    name = child.name
    path = child
    model_id = name if MODEL_ID_PATTERN.fullmatch(name) else None
    errors: list[ValidationIssue] = []
    if model_id is None:
        errors.append(
            ValidationIssue(
                code="invalid_model_id",
                message=(
                    f"model folder name {name!r} must start with a lowercase letter "
                    "or digit and contain only lowercase letters, digits, '.', '_' or '-'"
                ),
                file=None,
            )
        )
    try:
        resolved = child.resolve(strict=True)
    except OSError:
        errors.append(
            ValidationIssue(
                code="missing_snapshot",
                message=f"snapshot directory {name!r} cannot be resolved",
            )
        )
        return SnapshotScan(
            name=name,
            path=path,
            model_id=model_id,
            status="invalid",
            errors=tuple(errors),
        )
    if not resolved.is_relative_to(root):
        errors.append(
            ValidationIssue(
                code="path_outside_models_dir",
                message=(
                    f"snapshot directory {name!r} resolves outside the canonical "
                    "models directory"
                ),
            )
        )
        return SnapshotScan(
            name=name,
            path=path,
            model_id=model_id,
            status="invalid",
            errors=tuple(errors),
        )
    if not resolved.is_dir():
        errors.append(
            ValidationIssue(
                code="not_a_directory",
                message=f"snapshot path {name!r} is not a directory",
            )
        )
        return SnapshotScan(
            name=name,
            path=path,
            model_id=model_id,
            status="invalid",
            errors=tuple(errors),
        )
    if model_id is not None:
        try:
            result = _validate_snapshot(resolved, name=name, model_id=model_id)
        except _InvalidSnapshot as exc:
            errors.append(exc.issue)
        else:
            result.path = path
            return result
    result = SnapshotScan(
        name=name,
        path=path,
        model_id=model_id,
        status="invalid",
        errors=tuple(errors),
    )
    return result


def scan_models_directory(
    models_dir: Path, *, now: float | None = None
) -> DiscoveryScan:
    """Scan immediate child snapshot directories without modifying anything."""

    timestamp = time.time() if now is None else now
    requested = models_dir.expanduser()
    try:
        root = requested.resolve(strict=True)
    except OSError:
        return DiscoveryScan(
            models_dir=requested,
            scanned_at=timestamp,
            directory_error=ValidationIssue(
                code="models_directory_missing",
                message=f"canonical models directory does not exist: {requested}",
            ),
        )
    if not root.is_dir():
        return DiscoveryScan(
            models_dir=root,
            scanned_at=timestamp,
            directory_error=ValidationIssue(
                code="models_directory_not_directory",
                message=f"canonical models path is not a directory: {root}",
            ),
        )
    try:
        children = sorted(root.iterdir(), key=lambda item: item.name)
    except OSError:
        return DiscoveryScan(
            models_dir=root,
            scanned_at=timestamp,
            directory_error=ValidationIssue(
                code="models_directory_unreadable",
                message=f"canonical models directory is not readable: {root}",
            ),
        )
    snapshots: list[SnapshotScan] = []
    for child in children:
        if child.name.startswith("."):
            continue
        try:
            is_directory = child.is_dir()
        except OSError:
            is_directory = False
        if not is_directory:
            continue
        snapshots.append(_scan_child(root, child, now=timestamp))
    return DiscoveryScan(models_dir=root, scanned_at=timestamp, snapshots=snapshots)


def default_gpu_utilization(adapter: str) -> float:
    return ADAPTER_GPU_UTILIZATION.get(adapter, 0.20)


__all__ = [
    "ADAPTER_GPU_UTILIZATION",
    "ADAPTER_LANGUAGES",
    "ARCHITECTURE_FAMILIES",
    "DiscoveryScan",
    "SnapshotScan",
    "ValidationIssue",
    "default_gpu_utilization",
    "scan_models_directory",
]
