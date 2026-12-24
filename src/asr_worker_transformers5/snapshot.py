"""Read-only validation of local Transformers 5 model snapshots."""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr_worker_transformers5.errors import SnapshotValidationError
from asr_worker_transformers5.parsing import ManifestAdapterOptions

ADAPTER_VOXTRAL_REALTIME = "voxtral-realtime"
ADAPTER_HF_GENERIC = "hf-generic"

REQUIRED_FILES_BY_ADAPTER: dict[str, tuple[str, ...]] = {
    ADAPTER_VOXTRAL_REALTIME: ("config.json", "params.json", "tekken.json"),
    ADAPTER_HF_GENERIC: ("config.json",),
}
REQUIRED_ANY_FILES_BY_ADAPTER: dict[str, tuple[str, ...]] = {
    ADAPTER_VOXTRAL_REALTIME: (),
    ADAPTER_HF_GENERIC: (
        "tokenizer.json",
        "tokenizer_config.json",
        "processor_config.json",
        "preprocessor_config.json",
    ),
}

# architecture -> (model task, expected model_type values)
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

SUPPORTED_ARCHITECTURES = tuple(sorted(ARCHITECTURE_FAMILIES))
MAX_SAFETENSORS_HEADER_BYTES = 100_000_000

VOXTRAL_REALTIME_MODEL_TYPE = "voxtral_realtime"
VOXTRAL_REALTIME_ARCHITECTURE = "VoxtralRealtimeForConditionalGeneration"
VOXTRAL_REALTIME_DTYPE = "bfloat16"
VOXTRAL_SAMPLE_RATE = 16_000
GENERIC_WEIGHT_DTYPES = frozenset({"BF16", "F16", "F32"})

KNOWN_GENERIC_JSON_FILES = (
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


@dataclass(frozen=True)
class SnapshotInfo:
    path: Path
    adapter: str
    required_files: tuple[str, ...]
    weight_files: tuple[Path, ...]
    eos_token_id: int | None
    model_type: str | None
    architectures: tuple[str, ...]
    model_task: str | None
    dtype: str
    trust_local_code: bool = False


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


def _load_json_object(directory: Path, name: str) -> dict[str, Any]:
    payload = _load_json(directory, name)
    if not isinstance(payload, dict):
        raise SnapshotValidationError(
            f"snapshot file {name!r} must be a JSON object"
        )
    return payload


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


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _validate_safetensors_file(
    path: Path, *, allowed_dtypes: frozenset[str]
) -> None:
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
        value for name, value in header.items() if name != "__metadata__"
    ]
    if not tensors:
        raise SnapshotValidationError(
            f"snapshot weight file {path.name!r} contains no tensors"
        )
    data_start = 8 + header_length
    expected = ", ".join(sorted(allowed_dtypes))
    for tensor in tensors:
        if not isinstance(tensor, dict):
            raise SnapshotValidationError(
                f"snapshot weight file {path.name!r} has an invalid tensor entry"
            )
        dtype = tensor.get("dtype")
        if dtype not in allowed_dtypes:
            raise SnapshotValidationError(
                f"snapshot weight file {path.name!r} must contain {expected} "
                f"weights, found {dtype!r}"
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


def _weight_files(
    directory: Path, *, allowed_dtypes: frozenset[str]
) -> tuple[Path, ...]:
    candidates: set[Path] = set()
    direct = directory / "model.safetensors"
    if direct.is_file():
        # Prefer direct weights over a possibly stale sharded index, matching
        # Transformers' local loading order.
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
            "snapshot is missing safetensors weights "
            "(model.safetensors or model.safetensors.index.json)"
        )
    ordered = tuple(sorted(candidates, key=lambda item: item.name))
    for weight_file in ordered:
        _validate_safetensors_file(weight_file, allowed_dtypes=allowed_dtypes)
    return ordered


def _reject_voxtral_auto_map(
    directory: Path, artifacts: dict[str, dict[str, Any]]
) -> None:
    for name, payload in artifacts.items():
        if "auto_map" in payload:
            raise SnapshotValidationError(
                f"snapshot file {name!r} declares custom code via auto_map; "
                "the voxtral-realtime adapter only loads built-in Transformers "
                "classes and never fetches or executes custom remote code"
            )


def _validate_voxtral_processor_config(
    directory: Path, processor: dict[str, Any]
) -> None:
    processor_class = processor.get("processor_class")
    if processor_class != "VoxtralRealtimeProcessor":
        raise SnapshotValidationError(
            "snapshot file 'processor_config.json' must declare "
            "processor_class 'VoxtralRealtimeProcessor'"
        )
    feature_extractor = processor.get("feature_extractor")
    if not isinstance(feature_extractor, dict):
        raise SnapshotValidationError(
            "snapshot file 'processor_config.json' must define a feature_extractor object"
        )
    expected_values = {
        "sampling_rate": 16_000,
        "feature_size": 128,
        "hop_length": 160,
        "win_length": 400,
    }
    for key, expected in expected_values.items():
        actual = feature_extractor.get(key)
        if actual != expected or isinstance(actual, bool):
            raise SnapshotValidationError(
                f"snapshot file 'processor_config.json' feature_extractor "
                f"{key!r} must be {expected}, found {actual!r}"
            )


def _validate_voxtral_params(directory: Path) -> dict[str, Any]:
    params = _load_json_object(directory, "params.json")
    if not _positive_int(params.get("vocab_size")):
        raise SnapshotValidationError(
            "snapshot file 'params.json' must declare a positive integer vocab_size"
        )
    max_length = params.get("model_max_length", params.get("max_model_length"))
    if not _positive_int(max_length):
        raise SnapshotValidationError(
            "snapshot file 'params.json' must declare a positive integer "
            "model_max_length"
        )
    return params


def _validate_voxtral_tekken(directory: Path) -> dict[str, Any]:
    tekken = _load_json_object(directory, "tekken.json")
    vocab = tekken.get("vocab")
    if not isinstance(vocab, list) or not vocab:
        raise SnapshotValidationError(
            "snapshot file 'tekken.json' must contain a non-empty vocab list"
        )
    if not isinstance(tekken.get("config"), dict):
        raise SnapshotValidationError(
            "snapshot file 'tekken.json' must contain a config object"
        )
    special_tokens = tekken.get("special_tokens")
    if special_tokens is not None and not isinstance(special_tokens, list):
        raise SnapshotValidationError(
            "snapshot file 'tekken.json' special_tokens must be a list"
        )
    audio = tekken.get("audio")
    if not isinstance(audio, dict):
        raise SnapshotValidationError(
            "snapshot file 'tekken.json' must contain an audio object"
        )
    sampling_rate = audio.get("sampling_rate")
    if sampling_rate != VOXTRAL_SAMPLE_RATE or isinstance(sampling_rate, bool):
        raise SnapshotValidationError(
            "snapshot file 'tekken.json' audio.sampling_rate must be 16000"
        )
    encoding = audio.get("audio_encoding_config")
    if encoding is not None:
        if not isinstance(encoding, dict):
            raise SnapshotValidationError(
                "snapshot file 'tekken.json' audio.audio_encoding_config must be an object"
            )
        expected = {
            "num_mel_bins": 128,
            "hop_length": 160,
            "window_size": 400,
        }
        for key, value in expected.items():
            if key in encoding and encoding[key] != value:
                raise SnapshotValidationError(
                    f"snapshot file 'tekken.json' audio_encoding_config.{key} "
                    f"must be {value}"
                )
    return tekken


def _validate_voxtral_snapshot(
    directory: Path, options: ManifestAdapterOptions
) -> SnapshotInfo:
    config = _load_json_object(directory, "config.json")
    generation_config: dict[str, Any] | None = None
    processor_config: dict[str, Any] | None = None
    if (directory / "generation_config.json").is_file():
        generation_config = _load_json_object(directory, "generation_config.json")
    if (directory / "processor_config.json").is_file():
        processor_config = _load_json_object(directory, "processor_config.json")
    artifacts = {"config.json": config}
    if generation_config is not None:
        artifacts["generation_config.json"] = generation_config
    if processor_config is not None:
        artifacts["processor_config.json"] = processor_config
    _reject_voxtral_auto_map(directory, artifacts)

    model_type = config.get("model_type")
    architectures = config.get("architectures")
    if (
        model_type != VOXTRAL_REALTIME_MODEL_TYPE
        or not isinstance(architectures, list)
        or VOXTRAL_REALTIME_ARCHITECTURE not in architectures
    ):
        raise SnapshotValidationError(
            "snapshot config is not a Voxtral Realtime model configuration "
            f"(expected model_type {VOXTRAL_REALTIME_MODEL_TYPE!r} and "
            f"architecture {VOXTRAL_REALTIME_ARCHITECTURE!r})"
        )
    if not all(isinstance(item, str) for item in architectures):
        raise SnapshotValidationError(
            "snapshot file 'config.json' architectures must contain strings"
        )
    declared_dtype = config.get("dtype", config.get("torch_dtype"))
    if declared_dtype is None or str(declared_dtype).lower() not in {
        "bfloat16",
        "bf16",
    }:
        raise SnapshotValidationError(
            "snapshot config must declare bfloat16 (BF16) weights"
        )
    text_config = config.get("text_config")
    if not isinstance(text_config, dict):
        raise SnapshotValidationError(
            "snapshot file 'config.json' must contain a text_config object"
        )
    if not isinstance(config.get("audio_config"), dict):
        raise SnapshotValidationError(
            "snapshot file 'config.json' must contain an audio_config object"
        )
    if "vocab_size" in text_config and not _positive_int(text_config["vocab_size"]):
        raise SnapshotValidationError(
            "snapshot file 'config.json' text_config.vocab_size must be a positive integer"
        )

    _validate_voxtral_params(directory)
    tekken = _validate_voxtral_tekken(directory)
    if processor_config is not None:
        _validate_voxtral_processor_config(directory, processor_config)

    weight_files = _weight_files(directory, allowed_dtypes=frozenset({"BF16"}))

    eos_token_id = _first_int(text_config.get("eos_token_id"))
    if eos_token_id is None:
        eos_token_id = _first_int(config.get("eos_token_id"))
    if eos_token_id is None and generation_config is not None:
        eos_token_id = _first_int(generation_config.get("eos_token_id"))
    if eos_token_id is None:
        eos_token_id = _first_int(tekken.get("eos_token_id"))
    return SnapshotInfo(
        path=directory,
        adapter=ADAPTER_VOXTRAL_REALTIME,
        required_files=REQUIRED_FILES_BY_ADAPTER[ADAPTER_VOXTRAL_REALTIME],
        weight_files=weight_files,
        eos_token_id=eos_token_id,
        model_type=model_type,
        architectures=tuple(architectures),
        model_task="voxtral_realtime",
        dtype=VOXTRAL_REALTIME_DTYPE,
        trust_local_code=False,
    )


def _validate_local_auto_map(
    directory: Path, payload: dict[str, Any], *, file_name: str
) -> None:
    auto_map = payload.get("auto_map")
    if auto_map is None:
        return
    if not isinstance(auto_map, dict) or not auto_map:
        raise SnapshotValidationError(
            f"snapshot file {file_name!r} auto_map must be a non-empty object"
        )
    for key, value in auto_map.items():
        values = value if isinstance(value, list) else [value]
        if not isinstance(key, str) or not values:
            raise SnapshotValidationError(
                f"snapshot file {file_name!r} auto_map has an invalid entry {key!r}"
            )
        for entry in values:
            if not isinstance(entry, str) or not entry.strip():
                raise SnapshotValidationError(
                    f"snapshot file {file_name!r} auto_map {key!r} must reference "
                    "a local module.Class"
                )
            if "--" in entry or "://" in entry:
                raise SnapshotValidationError(
                    f"snapshot file {file_name!r} auto_map {key!r} references "
                    f"{entry!r}, which points at remote code; only local snapshot "
                    "code is allowed"
                )
            module, separator, class_name = entry.rpartition(".")
            if not separator or not module or not class_name:
                raise SnapshotValidationError(
                    f"snapshot file {file_name!r} auto_map {key!r} entry {entry!r} "
                    "must be in module.Class form"
                )
            parts = module.split(".")
            if any(part in {"", ".", ".."} or "/" in part or "\\" in part for part in parts):
                raise SnapshotValidationError(
                    f"snapshot file {file_name!r} auto_map {key!r} entry {entry!r} "
                    "has an invalid module path"
                )
            module_file = directory.joinpath(*parts).with_suffix(".py")
            package_file = directory.joinpath(*parts) / "__init__.py"
            candidates = [module_file, package_file]
            valid = False
            for candidate in candidates:
                try:
                    resolved = candidate.resolve(strict=True)
                except OSError:
                    continue
                if resolved.is_file() and resolved.is_relative_to(directory):
                    valid = True
                    break
            if not valid:
                expected = module_file.relative_to(directory).as_posix()
                raise SnapshotValidationError(
                    f"snapshot custom code file {expected!r} referenced by "
                    f"{file_name!r} auto_map {key!r} is missing or escapes the snapshot"
                )


def _validate_generic_processor_config(
    directory: Path,
    artifacts: dict[str, dict[str, Any]],
) -> None:
    for name in ("processor_config.json", "preprocessor_config.json"):
        payload = artifacts.get(name)
        if payload is None:
            continue
        sampling_rate = payload.get("sampling_rate")
        if sampling_rate is not None and (
            sampling_rate != VOXTRAL_SAMPLE_RATE
            or isinstance(sampling_rate, bool)
        ):
            raise SnapshotValidationError(
                f"snapshot file {name!r} sampling_rate must be 16000"
            )
        feature_extractor = payload.get("feature_extractor")
        if feature_extractor is not None:
            if not isinstance(feature_extractor, dict):
                raise SnapshotValidationError(
                    f"snapshot file {name!r} feature_extractor must be an object"
                )
            nested_rate = feature_extractor.get("sampling_rate")
            if nested_rate is not None and (
                nested_rate != VOXTRAL_SAMPLE_RATE
                or isinstance(nested_rate, bool)
            ):
                raise SnapshotValidationError(
                    f"snapshot file {name!r} feature_extractor.sampling_rate must be 16000"
                )


def _resolve_generic_task(
    config: dict[str, Any], options: ManifestAdapterOptions
) -> tuple[str, str, str]:
    architectures = config.get("architectures")
    if not isinstance(architectures, list) or not architectures:
        raise SnapshotValidationError(
            "snapshot file 'config.json' must declare a non-empty architectures list"
        )
    if not all(isinstance(item, str) for item in architectures):
        raise SnapshotValidationError(
            "snapshot file 'config.json' architectures must contain strings"
        )
    unsupported_names = [
        name for name in architectures if name not in ARCHITECTURE_FAMILIES
    ]
    if unsupported_names:
        declared = ", ".join(repr(name) for name in unsupported_names)
        supported = ", ".join(SUPPORTED_ARCHITECTURES)
        raise SnapshotValidationError(
            f"unsupported hf-generic model architecture(s): {declared}; "
            f"supported architectures: {supported}"
        )
    architecture = architectures[0]
    family_task, model_types = ARCHITECTURE_FAMILIES[architecture]
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise SnapshotValidationError(
            "snapshot file 'config.json' must declare a non-empty model_type"
        )
    if model_type not in model_types:
        expected = ", ".join(sorted(model_types))
        raise SnapshotValidationError(
            f"snapshot config model_type {model_type!r} does not match "
            f"architecture {architecture!r} (expected one of: {expected})"
        )
    if options.model_task != "auto" and options.model_task != family_task:
        raise SnapshotValidationError(
            f"adapter option model_task={options.model_task!r} is incompatible "
            f"with architecture {architecture!r}, which requires "
            f"model_task={family_task!r}"
        )
    return architecture, family_task, model_type


def _validate_generic_snapshot(
    directory: Path, options: ManifestAdapterOptions
) -> SnapshotInfo:
    required_any = REQUIRED_ANY_FILES_BY_ADAPTER[ADAPTER_HF_GENERIC]
    if not any((directory / name).is_file() for name in required_any):
        expected = ", ".join(required_any)
        raise SnapshotValidationError(
            "snapshot is missing tokenizer/processor configuration; expected "
            f"at least one of: {expected}"
        )

    artifacts: dict[str, dict[str, Any]] = {}
    for name in KNOWN_GENERIC_JSON_FILES:
        if (directory / name).is_file():
            artifacts[name] = _load_json_object(directory, name)

    config = artifacts["config.json"]
    architecture, model_task, model_type = _resolve_generic_task(config, options)
    if not all(
        isinstance(item, str) for item in config.get("architectures", [])
    ):
        raise SnapshotValidationError(
            "snapshot file 'config.json' architectures must contain strings"
        )

    has_auto_map = any("auto_map" in payload for payload in artifacts.values())
    if has_auto_map and not options.trust_local_code:
        source = next(
            name for name, payload in artifacts.items() if "auto_map" in payload
        )
        raise SnapshotValidationError(
            f"snapshot file {source!r} declares custom code via auto_map; "
            "remote code is never fetched. Set adapter option "
            "'trust_local_code': true only after auditing the local .py files "
            "inside the snapshot"
        )
    if options.trust_local_code:
        for name, payload in artifacts.items():
            _validate_local_auto_map(directory, payload, file_name=name)

    tokenizer = artifacts.get("tokenizer.json")
    if tokenizer is not None and not isinstance(tokenizer.get("model"), dict):
        raise SnapshotValidationError(
            "snapshot file 'tokenizer.json' must define a tokenizer model"
        )
    vocab = artifacts.get("vocab.json")
    if vocab is not None and not vocab:
        raise SnapshotValidationError(
            "snapshot file 'vocab.json' must not be empty"
        )
    merges_path = directory / "merges.txt"
    if merges_path.is_file() and not _read_bytes(directory, "merges.txt").strip():
        raise SnapshotValidationError("snapshot file 'merges.txt' is empty")
    _validate_generic_processor_config(directory, artifacts)

    weight_files = _weight_files(
        directory, allowed_dtypes=GENERIC_WEIGHT_DTYPES
    )
    eos_token_id = _first_int(config.get("eos_token_id"))
    if eos_token_id is None and "generation_config.json" in artifacts:
        eos_token_id = _first_int(
            artifacts["generation_config.json"].get("eos_token_id")
        )
    architectures = tuple(
        item for item in config["architectures"] if isinstance(item, str)
    )
    return SnapshotInfo(
        path=directory,
        adapter=ADAPTER_HF_GENERIC,
        required_files=REQUIRED_FILES_BY_ADAPTER[ADAPTER_HF_GENERIC],
        weight_files=weight_files,
        eos_token_id=eos_token_id,
        model_type=model_type,
        architectures=architectures,
        model_task=model_task,
        dtype=options.dtype,
        trust_local_code=options.trust_local_code,
    )


def validate_snapshot(
    snapshot_path: Path,
    *,
    adapter: str,
    options: ManifestAdapterOptions | None = None,
) -> SnapshotInfo:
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
        known = ", ".join(sorted(REQUIRED_FILES_BY_ADAPTER))
        raise SnapshotValidationError(
            f"unknown transformers5 adapter {adapter!r}; known adapters: {known}"
        )
    for name in required_files:
        _read_bytes(resolved, name)
    effective_options = options if options is not None else ManifestAdapterOptions()
    if adapter == ADAPTER_VOXTRAL_REALTIME:
        return _validate_voxtral_snapshot(resolved, effective_options)
    return _validate_generic_snapshot(resolved, effective_options)


__all__ = [
    "ADAPTER_HF_GENERIC",
    "ADAPTER_VOXTRAL_REALTIME",
    "ARCHITECTURE_FAMILIES",
    "GENERIC_WEIGHT_DTYPES",
    "REQUIRED_ANY_FILES_BY_ADAPTER",
    "REQUIRED_FILES_BY_ADAPTER",
    "SUPPORTED_ARCHITECTURES",
    "SnapshotInfo",
    "VOXTRAL_REALTIME_ARCHITECTURE",
    "VOXTRAL_REALTIME_MODEL_TYPE",
    "validate_snapshot",
]
