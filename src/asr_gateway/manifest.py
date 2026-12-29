"""Model manifest loading and validation.

The validator in this module is shared by the gateway, the supervisor, and the
target-host preflight script. It intentionally depends only on the Python
standard library so the offline preflight bundle can carry it without the
gateway's third-party runtime dependencies.
"""

from __future__ import annotations

import logging
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from asr_gateway.languages import canonicalize_languages
from asr_gateway.toml_io import TomlFileError, read_toml

logger = logging.getLogger("asr_gateway.manifest")

MODEL_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
ALLOWED_CAPABILITIES = frozenset(
    {"segments", "word_timestamps", "diarization", "translation", "native_long_form"}
)
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
DEFAULT_IDLE_TTL_SECONDS = 900
DEFAULT_CHUNK_MAX_SECONDS = 30.0
DEFAULT_CAPABILITIES: dict[str, bool] = {
    "segments": True,
    "word_timestamps": False,
    "diarization": False,
    "translation": False,
}


class ManifestError(Exception):
    """Raised when the model manifest is missing or invalid."""


@dataclass(frozen=True)
class AdapterSpec:
    """A known worker adapter and the snapshot files it requires."""

    runtime: str
    required_files: tuple[str, ...] = ()
    required_any_files: tuple[str, ...] = ()
    weight_suffix: str | None = ".safetensors"


ADAPTERS: dict[str, AdapterSpec] = {
    "fake": AdapterSpec(runtime="fake", weight_suffix=None),
    "fihria": AdapterSpec(
        runtime="worker-qwen-hf",
        required_files=("config.json",),
        required_any_files=("tokenizer.json", "tokenizer_config.json"),
    ),
    "moulsot": AdapterSpec(
        runtime="worker-qwen-hf",
        required_files=("config.json",),
        required_any_files=("tokenizer.json", "tokenizer_config.json"),
    ),
    "voxtral-vllm": AdapterSpec(
        runtime="worker-vllm",
        required_files=("config.json", "params.json", "tekken.json"),
    ),
    "voxtral-realtime": AdapterSpec(
        runtime="worker-transformers5",
        required_files=("config.json", "params.json", "tekken.json"),
    ),
    "hf-generic": AdapterSpec(
        runtime="worker-transformers5",
        required_files=("config.json",),
        required_any_files=(
            "tokenizer.json",
            "tokenizer_config.json",
            "processor_config.json",
            "preprocessor_config.json",
        ),
    ),
}

_MODEL_FIELDS = frozenset(
    {
        "id",
        "enabled",
        "aliases",
        "adapter",
        "path",
        "worker_url",
        "gpu_ids",
        "gpu_memory_utilization",
        "tensor_parallel_size",
        "preload",
        "idle_ttl_seconds",
        "chunk_max_seconds",
        "languages",
        "capabilities",
        "worker_concurrency",
        "adapter_options",
    }
)
_MANIFEST_FIELDS = frozenset({"allow_gpu_oversubscription", "models"})


@dataclass
class ModelEntry:
    id: str
    adapter: str
    enabled: bool = False
    aliases: list[str] = field(default_factory=list)
    path: Path | None = None
    # Transitional direct worker endpoint used until the supervisor owns routing.
    worker_url: str | None = None
    gpu_ids: list[int] = field(default_factory=list)
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION
    tensor_parallel_size: int = 1
    preload: bool = False
    idle_ttl_seconds: int = DEFAULT_IDLE_TTL_SECONDS
    chunk_max_seconds: float = DEFAULT_CHUNK_MAX_SECONDS
    languages: list[str] = field(default_factory=list)
    capabilities: dict[str, bool] = field(
        default_factory=lambda: dict(DEFAULT_CAPABILITIES)
    )
    worker_concurrency: int = 1
    adapter_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.id = validate_model_reference(self.id, label="model id")
        self.aliases = [
            validate_model_reference(value, label="alias") for value in self.aliases
        ]
        if self.adapter not in ADAPTERS:
            known = ", ".join(sorted(ADAPTERS))
            raise ValueError(
                f"unknown adapter {self.adapter!r}; known adapters: {known}"
            )
        if isinstance(self.path, str):
            self.path = Path(self.path)
        if self.worker_url is not None:
            self.worker_url = _validate_worker_url(self.worker_url)
        unknown_gpu = [gpu_id for gpu_id in self.gpu_ids if gpu_id < 0]
        if unknown_gpu:
            # The cross-field validator reports the indexed negative GPU ID;
            # keep direct construction from accepting an invalid list.
            raise ValueError(
                "gpu_ids entries must be non-negative GPU IDs, "
                f"got {unknown_gpu[0]}"
            )
        self.gpu_memory_utilization = _require_number(
            self.gpu_memory_utilization, "gpu_memory_utilization"
        )
        if not (0.0 < self.gpu_memory_utilization <= 1.0):
            raise ValueError(
                "gpu_memory_utilization must be greater than 0 and at most 1, "
                f"got {self.gpu_memory_utilization}"
            )
        self.chunk_max_seconds = _require_number(
            self.chunk_max_seconds, "chunk_max_seconds"
        )
        if self.chunk_max_seconds <= 0.0:
            raise ValueError(
                "chunk_max_seconds must be greater than 0, "
                f"got {self.chunk_max_seconds}"
            )
        if self.idle_ttl_seconds < 0:
            raise ValueError(
                f"idle_ttl_seconds must be at least 0, got {self.idle_ttl_seconds}"
            )
        if self.tensor_parallel_size < 1:
            raise ValueError(
                "tensor_parallel_size must be at least 1, "
                f"got {self.tensor_parallel_size}"
            )
        if self.worker_concurrency < 1:
            raise ValueError(
                "worker_concurrency must be at least 1, "
                f"got {self.worker_concurrency}"
            )
        self.languages = canonicalize_languages(self.languages)
        unknown = sorted(set(self.capabilities) - ALLOWED_CAPABILITIES)
        if unknown:
            known = ", ".join(sorted(ALLOWED_CAPABILITIES))
            names = ", ".join(repr(name) for name in unknown)
            raise ValueError(f"unknown capability {names}; known capabilities: {known}")
        if any(not isinstance(value, bool) for value in self.capabilities.values()):
            raise ValueError("capabilities values must be booleans")
        if not isinstance(self.adapter_options, dict):
            raise ValueError("adapter_options must be a table")

    @property
    def worker_base_url(self) -> str:
        if self.worker_url is None:
            raise ValueError(f"model {self.id!r} has no worker URL")
        return str(self.worker_url).rstrip("/")


@dataclass
class Manifest:
    allow_gpu_oversubscription: bool = False
    models: list[ModelEntry] = field(default_factory=list)

    @classmethod
    def model_validate(cls, raw: Any) -> Manifest:
        return _parse_manifest_data(raw)

    @property
    def known_references(self) -> frozenset[str]:
        """Every declared model ID and alias, including disabled templates."""

        references: set[str] = set()
        for entry in self.models:
            references.add(entry.id)
            references.update(entry.aliases)
        return frozenset(references)


class ModelRegistry:
    """Resolves enabled models by public ID or alias. There is no default model."""

    def __init__(self, models: list[ModelEntry]) -> None:
        self._entries: list[ModelEntry] = []
        self._by_reference: dict[str, ModelEntry] = {}
        self.replace_models(models)

    def replace_models(self, models: list[ModelEntry]) -> None:
        self._entries = list(models)
        self._by_reference = {}
        for entry in self._entries:
            if not entry.enabled:
                continue
            self._by_reference[entry.id] = entry
            for alias in entry.aliases:
                self._by_reference[alias] = entry

    @property
    def entries(self) -> list[ModelEntry]:
        return list(self._entries)

    @property
    def enabled_models(self) -> list[ModelEntry]:
        return [entry for entry in self._entries if entry.enabled]

    def resolve(self, reference: str) -> ModelEntry | None:
        return self._by_reference.get(reference)

    def resolve_for_processing(self, reference: str) -> ModelEntry | None:
        """Resolve definitions even when disabled, for draining accepted jobs."""

        for entry in self._entries:
            if reference == entry.id or reference in entry.aliases:
                return entry
        return None


def _require_number(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite")
    return number


def _validate_worker_url(value: Any) -> str:
    if not isinstance(value, str):
        raise ValueError("worker_url must be a string")
    parsed = urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("worker_url must be an absolute http or https URL")
    return value


def _parse_manifest_data(raw: Any) -> Manifest:
    if not isinstance(raw, dict):
        raise ManifestError("model manifest root must be a TOML table")
    unknown_root = sorted(set(raw) - _MANIFEST_FIELDS)
    if unknown_root:
        names = ", ".join(repr(name) for name in unknown_root)
        raise ManifestError(f"unknown field {names}")

    allow_oversubscription = raw.get("allow_gpu_oversubscription", False)
    if not isinstance(allow_oversubscription, bool):
        raise ManifestError("allow_gpu_oversubscription: value is not a valid boolean")

    raw_models = raw.get("models", [])
    if not isinstance(raw_models, list):
        raise ManifestError("models: value is not a valid list")

    models: list[ModelEntry] = []
    for index, raw_model in enumerate(raw_models):
        prefix = f"models.{index}"
        if not isinstance(raw_model, dict):
            raise ManifestError(f"{prefix}: value is not a valid table")
        unknown = sorted(set(raw_model) - _MODEL_FIELDS)
        if unknown:
            names = ", ".join(repr(name) for name in unknown)
            raise ManifestError(f"{prefix}: unknown field {names}")
        if "id" not in raw_model:
            raise ManifestError(f"{prefix}.id: Field required")
        if "adapter" not in raw_model:
            raise ManifestError(f"{prefix}.adapter: Field required")

        model_id = raw_model["id"]
        if not isinstance(model_id, str):
            raise ManifestError(f"{prefix}.id: value is not a valid string")
        adapter = raw_model["adapter"]
        if not isinstance(adapter, str) or not adapter:
            raise ManifestError(f"{prefix}.adapter: value is not a valid string")

        enabled = raw_model.get("enabled", False)
        if not isinstance(enabled, bool):
            raise ManifestError(f"{prefix}.enabled: value is not a valid boolean")

        raw_aliases = raw_model.get("aliases", [])
        if not isinstance(raw_aliases, list) or any(
            not isinstance(alias, str) for alias in raw_aliases
        ):
            raise ManifestError(f"{prefix}.aliases: value is not a list of strings")

        path_value = raw_model.get("path")
        path: Path | None
        if path_value is None:
            path = None
        elif isinstance(path_value, str):
            path = Path(path_value)
        else:
            raise ManifestError(f"{prefix}.path: value is not a valid path")

        worker_url_value = raw_model.get("worker_url")
        try:
            worker_url = (
                None
                if worker_url_value is None
                else _validate_worker_url(worker_url_value)
            )
        except ValueError as exc:
            raise ManifestError(f"{prefix}.worker_url: {exc}") from None

        raw_gpu_ids = raw_model.get("gpu_ids", [])
        if not isinstance(raw_gpu_ids, list) or any(
            isinstance(gpu_id, bool) or not isinstance(gpu_id, int)
            for gpu_id in raw_gpu_ids
        ):
            raise ManifestError(f"{prefix}.gpu_ids: value is not a list of integers")

        try:
            gpu_utilization = _require_number(
                raw_model.get(
                    "gpu_memory_utilization", DEFAULT_GPU_MEMORY_UTILIZATION
                ),
                "gpu_memory_utilization",
            )
        except ValueError as exc:
            raise ManifestError(f"{prefix}: {exc}") from None
        if not (0.0 < gpu_utilization <= 1.0):
            raise ManifestError(
                f"{prefix}.gpu_memory_utilization: must be greater than 0 and "
                f"at most 1, got {gpu_utilization}"
            )

        try:
            chunk_max_seconds = _require_number(
                raw_model.get("chunk_max_seconds", DEFAULT_CHUNK_MAX_SECONDS),
                "chunk_max_seconds",
            )
        except ValueError as exc:
            raise ManifestError(f"{prefix}: {exc}") from None
        if chunk_max_seconds <= 0.0:
            raise ManifestError(
                f"{prefix}.chunk_max_seconds: must be greater than 0, "
                f"got {chunk_max_seconds}"
            )

        tensor_parallel_size = raw_model.get("tensor_parallel_size", 1)
        if isinstance(tensor_parallel_size, bool) or not isinstance(
            tensor_parallel_size, int
        ):
            raise ManifestError(f"{prefix}.tensor_parallel_size: value is not an integer")
        if tensor_parallel_size < 1:
            raise ManifestError(
                f"{prefix}.tensor_parallel_size: must be at least 1, "
                f"got {tensor_parallel_size}"
            )

        preload = raw_model.get("preload", False)
        if not isinstance(preload, bool):
            raise ManifestError(f"{prefix}.preload: value is not a valid boolean")

        idle_ttl_seconds = raw_model.get("idle_ttl_seconds", DEFAULT_IDLE_TTL_SECONDS)
        if isinstance(idle_ttl_seconds, bool) or not isinstance(idle_ttl_seconds, int):
            raise ManifestError(f"{prefix}.idle_ttl_seconds: value is not an integer")
        if idle_ttl_seconds < 0:
            raise ManifestError(
                f"{prefix}.idle_ttl_seconds: must be at least 0, got {idle_ttl_seconds}"
            )

        worker_concurrency = raw_model.get("worker_concurrency", 1)
        if isinstance(worker_concurrency, bool) or not isinstance(
            worker_concurrency, int
        ):
            raise ManifestError(f"{prefix}.worker_concurrency: value is not an integer")
        if worker_concurrency < 1:
            raise ManifestError(
                f"{prefix}.worker_concurrency: must be at least 1, "
                f"got {worker_concurrency}"
            )

        raw_languages = raw_model.get("languages", [])
        if not isinstance(raw_languages, list) or any(
            not isinstance(language, str) for language in raw_languages
        ):
            raise ManifestError(f"{prefix}.languages: value is not a list of strings")

        raw_capabilities = raw_model.get(
            "capabilities", dict(DEFAULT_CAPABILITIES)
        )
        if not isinstance(raw_capabilities, dict) or any(
            not isinstance(key, str) for key in raw_capabilities
        ):
            raise ManifestError(f"{prefix}.capabilities: value is not a table")
        capabilities: dict[str, bool] = {}
        for key, value in raw_capabilities.items():
            if not isinstance(value, bool):
                raise ManifestError(
                    f"{prefix}.capabilities.{key}: value is not a valid boolean"
                )
            capabilities[key] = value

        adapter_options = raw_model.get("adapter_options", {})
        if not isinstance(adapter_options, dict) or any(
            not isinstance(key, str) for key in adapter_options
        ):
            raise ManifestError(f"{prefix}.adapter_options: value is not a table")

        try:
            entry = ModelEntry(
                id=model_id,
                adapter=adapter,
                enabled=enabled,
                aliases=list(raw_aliases),
                path=path,
                worker_url=worker_url,
                gpu_ids=list(raw_gpu_ids),
                gpu_memory_utilization=gpu_utilization,
                tensor_parallel_size=tensor_parallel_size,
                preload=preload,
                idle_ttl_seconds=idle_ttl_seconds,
                chunk_max_seconds=chunk_max_seconds,
                languages=list(raw_languages),
                capabilities=capabilities,
                worker_concurrency=worker_concurrency,
                adapter_options=dict(adapter_options),
            )
        except ValueError as exc:
            raise ManifestError(f"{prefix}: {exc}") from None
        models.append(entry)

    return Manifest(
        allow_gpu_oversubscription=allow_oversubscription,
        models=models,
    )


def load_manifest(path: Path, *, log_warnings: bool = True) -> Manifest:
    try:
        raw = read_toml(path, "model manifest")
    except TomlFileError as exc:
        raise ManifestError(str(exc)) from None

    try:
        manifest = Manifest.model_validate(raw)
    except ManifestError as exc:
        raise ManifestError(
            f"invalid model manifest {path}: {exc}"
        ) from None

    if log_warnings:
        for warning in validate_manifest(manifest):
            logger.warning(warning, extra={"event": "manifest.warning", "error": warning})
    else:
        validate_manifest(manifest)
    return manifest


def validate_model_reference(value: str, *, label: str) -> str:
    if not isinstance(value, str) or not MODEL_ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"{label} {value!r} must start with a lowercase letter or digit and contain "
            "only lowercase letters, digits, '.', '_' or '-'"
        )
    return value


def validate_manifest(manifest: Manifest) -> list[str]:
    """Validate a parsed manifest and return non-fatal warnings.

    Used by gateway startup and reusable by supervisor/preflight tooling.
    Raises ``ManifestError`` for any invalid configuration.
    """

    _validate_references(manifest)
    _validate_capabilities(manifest)
    _validate_gpu_layout(manifest)
    _validate_enabled_snapshots(manifest)
    return _validate_reservations(manifest)


def _validate_capabilities(manifest: Manifest) -> None:
    unsupported = ("word_timestamps", "diarization", "translation")
    for entry in manifest.models:
        enabled_unsupported = [
            name for name in unsupported if entry.capabilities.get(name, False)
        ]
        if enabled_unsupported:
            listed = ", ".join(repr(name) for name in enabled_unsupported)
            raise ManifestError(
                f"model {entry.id!r} declares unsupported v1 capabilities: {listed}; "
                "set them to false"
            )


def _validate_references(manifest: Manifest) -> None:
    references: dict[str, str] = {}
    for entry in manifest.models:
        for reference in [entry.id, *entry.aliases]:
            if reference in references:
                raise ManifestError(
                    f"model reference {reference!r} is declared by both "
                    f"{references[reference]!r} and {entry.id!r}"
                )
            references[reference] = entry.id


def _validate_gpu_layout(manifest: Manifest) -> None:
    for entry in manifest.models:
        for index, gpu_id in enumerate(entry.gpu_ids):
            if gpu_id < 0:
                raise ManifestError(
                    f"model {entry.id!r} gpu_ids[{index}] must be a non-negative GPU ID, "
                    f"got {gpu_id}"
                )
        if len(set(entry.gpu_ids)) != len(entry.gpu_ids):
            raise ManifestError(
                f"model {entry.id!r} gpu_ids contains duplicate GPU IDs: {entry.gpu_ids}"
            )
        if entry.gpu_ids and entry.tensor_parallel_size != len(entry.gpu_ids):
            raise ManifestError(
                f"model {entry.id!r} tensor_parallel_size ({entry.tensor_parallel_size}) "
                f"must equal the number of listed gpu_ids ({len(entry.gpu_ids)})"
            )
        if not entry.gpu_ids and entry.tensor_parallel_size > 1:
            raise ManifestError(
                f"model {entry.id!r} sets tensor_parallel_size="
                f"{entry.tensor_parallel_size} but declares no gpu_ids"
            )
        if entry.enabled and not entry.gpu_ids:
            raise ManifestError(
                f"enabled model {entry.id!r} requires at least one GPU in gpu_ids"
            )


def _validate_enabled_snapshots(manifest: Manifest) -> None:
    for entry in manifest.models:
        if not entry.enabled:
            continue
        if entry.path is None:
            raise ManifestError(
                f"enabled model {entry.id!r} requires a path to a local snapshot directory"
            )
        if not entry.path.is_absolute():
            raise ManifestError(
                f"enabled model {entry.id!r} path must be absolute: {entry.path}"
            )
        if not entry.path.is_dir():
            raise ManifestError(
                f"enabled model {entry.id!r} path is not a readable directory: {entry.path}"
            )
        if not os.access(entry.path, os.R_OK | os.X_OK):
            raise ManifestError(
                f"enabled model {entry.id!r} path is not readable: {entry.path}"
            )

        spec = ADAPTERS[entry.adapter]
        missing = _missing_snapshot_files(entry.path, spec)
        if missing:
            raise ManifestError(
                f"enabled model {entry.id!r} snapshot directory {entry.path} is missing "
                f"required files for adapter {entry.adapter!r}: {', '.join(missing)}"
            )


def _missing_snapshot_files(path: Path, spec: AdapterSpec) -> list[str]:
    missing: list[str] = []
    for name in spec.required_files:
        if not _readable_file(path / name):
            missing.append(name)
    if spec.required_any_files and not any(
        _readable_file(path / name) for name in spec.required_any_files
    ):
        missing.append("one of " + ", ".join(spec.required_any_files))
    if spec.weight_suffix is not None:
        try:
            has_weights = any(
                candidate.name.endswith(spec.weight_suffix) and _readable_file(candidate)
                for candidate in path.iterdir()
            )
        except OSError as exc:
            raise ManifestError(
                f"enabled model snapshot directory {path} cannot be listed: {exc}"
            ) from None
        if not has_weights:
            missing.append(f"*{spec.weight_suffix}")
    return missing


def _readable_file(path: Path) -> bool:
    return path.is_file() and os.access(path, os.R_OK)


def _validate_reservations(manifest: Manifest) -> list[str]:
    usage: dict[int, list[tuple[str, float]]] = {}
    for entry in manifest.models:
        if not entry.enabled:
            continue
        for gpu_id in entry.gpu_ids:
            usage.setdefault(gpu_id, []).append((entry.id, entry.gpu_memory_utilization))

    warnings: list[str] = []
    for gpu_id in sorted(usage):
        reservations = usage[gpu_id]
        total = sum(utilization for _, utilization in reservations)
        if total <= 1.0 + 1e-9:
            continue
        breakdown = ", ".join(
            f"{model_id}={utilization:.2f}"
            for model_id, utilization in reservations
        )
        message = (
            f"GPU {gpu_id} is oversubscribed: enabled models reserve {total:.2f} "
            f"({breakdown}), exceeding the 1.0 gpu_memory_utilization budget"
        )
        if manifest.allow_gpu_oversubscription:
            warnings.append(
                message + " (allowed by allow_gpu_oversubscription = true)"
            )
        else:
            raise ManifestError(
                message
                + "; lower gpu_memory_utilization, change gpu_ids, disable a model, "
                "or set allow_gpu_oversubscription = true"
            )
    return warnings
