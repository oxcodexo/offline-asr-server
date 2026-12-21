"""Model manifest loading and validation."""

from __future__ import annotations

import os
import re
from pathlib import Path

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from asr_gateway.toml_io import TomlFileError, format_validation_errors, read_toml

MODEL_ID_PATTERN = re.compile(r"^[a-z0-9][a-z0-9._-]*$")


class ManifestError(Exception):
    """Raised when the model manifest is missing or invalid."""


class ModelEntry(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    enabled: bool = False
    adapter: str = Field(min_length=1)
    path: Path | None = None
    worker_url: AnyHttpUrl | None = None
    aliases: list[str] = Field(default_factory=list)
    # These are part of the forward manifest schema; ticket 02 consumes them.
    languages: list[str] = Field(default_factory=list)
    capabilities: dict[str, bool] = Field(default_factory=dict)

    @field_validator("id")
    @classmethod
    def validate_id(cls, value: str) -> str:
        return _validate_reference(value, label="model id")

    @field_validator("aliases")
    @classmethod
    def validate_aliases(cls, values: list[str]) -> list[str]:
        return [_validate_reference(value, label="alias") for value in values]

    @property
    def worker_base_url(self) -> str:
        if self.worker_url is None:
            raise ValueError(f"model {self.id!r} has no worker URL")
        return str(self.worker_url).rstrip("/")


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[ModelEntry] = Field(default_factory=list)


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


def load_manifest(path: Path) -> Manifest:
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

    _validate_manifest(manifest)
    return manifest


def _validate_reference(value: str, *, label: str) -> str:
    if not MODEL_ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"{label} {value!r} must start with a lowercase letter or digit and contain "
            "only lowercase letters, digits, '.', '_' or '-'"
        )
    return value


def _validate_manifest(manifest: Manifest) -> None:
    references: dict[str, str] = {}
    for entry in manifest.models:
        for reference in [entry.id, *entry.aliases]:
            if reference in references:
                raise ManifestError(
                    f"model reference {reference!r} is declared by both "
                    f"{references[reference]!r} and {entry.id!r}"
                )
            references[reference] = entry.id

    for entry in manifest.models:
        if not entry.enabled:
            continue
        if entry.path is None:
            raise ManifestError(f"enabled model {entry.id!r} requires a path")
        if not entry.path.is_absolute():
            raise ManifestError(f"enabled model {entry.id!r} path must be absolute")
        if not entry.path.is_dir():
            raise ManifestError(
                f"enabled model {entry.id!r} path is not a readable directory: {entry.path}"
            )
        if not os.access(entry.path, os.R_OK | os.X_OK):
            raise ManifestError(
                f"enabled model {entry.id!r} path is not readable: {entry.path}"
            )
        if entry.worker_url is None:
            raise ManifestError(f"enabled model {entry.id!r} requires a worker_url")
