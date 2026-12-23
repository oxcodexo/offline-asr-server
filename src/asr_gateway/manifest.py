"""Model manifest loading and validation.

The validator in this module is shared by the gateway, the supervisor, and the
target-host preflight script.
"""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from asr_gateway.languages import canonicalize_languages
from asr_gateway.toml_io import TomlFileError, format_validation_errors, read_toml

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


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    enabled: bool = False
    aliases: list[str] = Field(default_factory=list)
    adapter: str = Field(min_length=1)
    path: Path | None = None
    # Transitional direct worker endpoint used until the supervisor owns routing.
    worker_url: AnyHttpUrl | None = None
    gpu_ids: list[int] = Field(default_factory=list)
    gpu_memory_utilization: float = Field(
        default=DEFAULT_GPU_MEMORY_UTILIZATION, gt=0, le=1
    )
    tensor_parallel_size: int = Field(default=1, ge=1)
    preload: bool = False
    idle_ttl_seconds: int = Field(default=DEFAULT_IDLE_TTL_SECONDS, ge=0)
    chunk_max_seconds: float = Field(default=DEFAULT_CHUNK_MAX_SECONDS, gt=0)
    languages: list[str] = Field(default_factory=list)
    capabilities: dict[str, bool] = Field(
        default_factory=lambda: dict(DEFAULT_CAPABILITIES)
    )
    worker_concurrency: int = Field(default=1, ge=1)
    adapter_options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        return validate_model_reference(value, label="model id")

    @field_validator("aliases")
    @classmethod
    def validate_aliases(cls, values: list[str]) -> list[str]:
        return [validate_model_reference(value, label="alias") for value in values]

    @field_validator("adapter")
    @classmethod
    def validate_adapter(cls, value: str) -> str:
        if value not in ADAPTERS:
            known = ", ".join(sorted(ADAPTERS))
            raise ValueError(f"unknown adapter {value!r}; known adapters: {known}")
        return value

    @field_validator("languages")
    @classmethod
    def validate_languages(cls, values: list[str]) -> list[str]:
        return canonicalize_languages(values)

    @field_validator("capabilities")
    @classmethod
    def validate_capabilities(cls, values: dict[str, bool]) -> dict[str, bool]:
        unknown = sorted(set(values) - ALLOWED_CAPABILITIES)
        if unknown:
            known = ", ".join(sorted(ALLOWED_CAPABILITIES))
            names = ", ".join(repr(name) for name in unknown)
            raise ValueError(f"unknown capability {names}; known capabilities: {known}")
        return values

    @property
    def worker_base_url(self) -> str:
        if self.worker_url is None:
            raise ValueError(f"model {self.id!r} has no worker URL")
        return str(self.worker_url).rstrip("/")


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allow_gpu_oversubscription: bool = False
    models: list[ModelEntry] = Field(default_factory=list)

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
        self._entries = models
        self._by_reference: dict[str, ModelEntry] = {}
        for entry in models:
            if not entry.enabled:
                continue
            self._by_reference[entry.id] = entry
            for alias in entry.aliases:
                self._by_reference[alias] = entry

    @property
    def enabled_models(self) -> list[ModelEntry]:
        return [entry for entry in self._entries if entry.enabled]

    def resolve(self, reference: str) -> ModelEntry | None:
        return self._by_reference.get(reference)


def load_manifest(path: Path, *, log_warnings: bool = True) -> Manifest:
    try:
        raw = read_toml(path, "model manifest")
    except TomlFileError as exc:
        raise ManifestError(str(exc)) from None

    try:
        manifest = Manifest.model_validate(raw)
    except ValidationError as exc:
        raise ManifestError(
            f"invalid model manifest {path}: {format_validation_errors(exc)}"
        ) from None

    if log_warnings:
        for warning in validate_manifest(manifest):
            logger.warning(warning, extra={"event": "manifest.warning", "error": warning})
    else:
        validate_manifest(manifest)
    return manifest


def validate_model_reference(value: str, *, label: str) -> str:
    if not MODEL_ID_PATTERN.fullmatch(value):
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
