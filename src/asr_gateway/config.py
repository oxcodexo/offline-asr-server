"""File-based gateway configuration and secret loading."""

from __future__ import annotations

import hmac
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from asr_gateway.manifest import (
    MODEL_ID_PATTERN,
    Manifest,
    ManifestError,
    ModelRegistry,
    load_manifest,
)
from asr_gateway.toml_io import TomlFileError, format_validation_errors, read_toml

DEFAULT_RATE_LIMIT_PER_MINUTE = 60


class ConfigError(Exception):
    """Raised when gateway configuration is missing or invalid."""


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="0.0.0.0", min_length=1)
    port: int = Field(default=8080, ge=1, le=65535)


class StateSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: Path


class LimitSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sync_max_duration_seconds: float = Field(default=120.0, gt=0)
    max_upload_bytes: int = Field(default=200 * 1024 * 1024, gt=0)


class WorkerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_timeout_seconds: float = Field(default=300.0, gt=0)


class ManifestSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path


class GatewaySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: ServerSettings = Field(default_factory=ServerSettings)
    state: StateSettings
    limits: LimitSettings = Field(default_factory=LimitSettings)
    worker: WorkerSettings = Field(default_factory=WorkerSettings)
    manifest: ManifestSettings


class ApiKeySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(min_length=1)
    key: SecretStr
    allowed_models: list[str] | None = None
    rate_limit_per_minute: int = Field(
        default=DEFAULT_RATE_LIMIT_PER_MINUTE, ge=1
    )

    @field_validator("key")
    @classmethod
    def key_must_not_be_empty(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value():
            raise ValueError("API key must not be empty")
        return value

    @field_validator("allowed_models")
    @classmethod
    def allowed_models_must_be_valid_references(
        cls, values: list[str] | None
    ) -> list[str] | None:
        if values is None:
            return None
        for value in values:
            if not MODEL_ID_PATTERN.fullmatch(value):
                raise ValueError(
                    f"allowed model reference {value!r} must start with a lowercase "
                    "letter or digit and contain only lowercase letters, digits, "
                    "'.', '_' or '-'"
                )
        return values


class ApiSecrets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    keys: list[ApiKeySettings] = Field(min_length=1)

    @model_validator(mode="after")
    def keys_must_be_unique(self) -> Self:
        labels: set[str] = set()
        key_values: list[tuple[str, str]] = []
        for api_key in self.keys:
            if api_key.label in labels:
                raise ValueError(f"duplicate API key label: {api_key.label!r}")
            labels.add(api_key.label)
            key_values.append((api_key.label, api_key.key.get_secret_value()))

        for index, (label, value) in enumerate(key_values):
            for other_label, other_value in key_values[index + 1 :]:
                if hmac.compare_digest(
                    value.encode("utf-8"), other_value.encode("utf-8")
                ):
                    raise ValueError(
                        f"API keys {label!r} and {other_label!r} have the same value"
                    )
        return self


class WorkerSecrets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    internal_token: SecretStr

    @field_validator("internal_token")
    @classmethod
    def token_must_not_be_empty(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value():
            raise ValueError("worker.internal_token must not be empty")
        return value


class Secrets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api: ApiSecrets
    worker: WorkerSecrets


@dataclass(frozen=True)
class ApiPrincipal:
    label: str
    allowed_models: frozenset[str] | None = None
    rate_limit_per_minute: int = DEFAULT_RATE_LIMIT_PER_MINUTE

    def allows_model(self, model_id: str, aliases: Sequence[str] = ()) -> bool:
        if self.allowed_models is None:
            return True
        return model_id in self.allowed_models or any(
            alias in self.allowed_models for alias in aliases
        )


@dataclass(frozen=True)
class Settings:
    gateway: GatewaySettings
    secrets: Secrets = field(repr=False)
    manifest: Manifest
    state_directory: Path

    def authenticate(self, presented_key: str) -> ApiPrincipal | None:
        presented = presented_key.encode("utf-8")
        for api_key in self.secrets.api.keys:
            if hmac.compare_digest(
                api_key.key.get_secret_value().encode("utf-8"), presented
            ):
                allowed = (
                    None
                    if api_key.allowed_models is None
                    else frozenset(api_key.allowed_models)
                )
                return ApiPrincipal(
                    label=api_key.label,
                    allowed_models=allowed,
                    rate_limit_per_minute=api_key.rate_limit_per_minute,
                )
        return None

    @property
    def internal_token(self) -> str:
        return self.secrets.worker.internal_token.get_secret_value()


def load_settings(config_path: Path, secrets_path: Path) -> Settings:
    config_path = config_path.resolve()
    secrets_path = secrets_path.resolve()

    try:
        raw_config = read_toml(config_path, "configuration file")
    except TomlFileError as exc:
        raise ConfigError(str(exc)) from None
    try:
        gateway = GatewaySettings.model_validate(raw_config)
    except ValidationError as exc:
        raise ConfigError(
            f"invalid configuration {config_path}: {format_validation_errors(exc)}"
        ) from None

    try:
        raw_secrets = read_toml(secrets_path, "secrets file", detailed_errors=False)
    except TomlFileError as exc:
        raise ConfigError(str(exc)) from None
    try:
        secrets = Secrets.model_validate(raw_secrets)
    except ValidationError as exc:
        raise ConfigError(
            f"invalid secrets file {secrets_path}: {format_validation_errors(exc)}"
        ) from None

    config_directory = config_path.parent
    gateway.state.directory = _resolve_path(config_directory, gateway.state.directory)
    gateway.manifest.path = _resolve_path(config_directory, gateway.manifest.path)

    try:
        manifest = load_manifest(gateway.manifest.path)
    except ManifestError as exc:
        raise ConfigError(str(exc)) from None

    _validate_api_key_allowlists(secrets, manifest)

    state_directory = gateway.state.directory
    _prepare_state_directory(state_directory)

    return Settings(
        gateway=gateway,
        secrets=secrets,
        manifest=manifest,
        state_directory=state_directory,
    )


def _validate_api_key_allowlists(secrets: Secrets, manifest: Manifest) -> None:
    known = ModelRegistry(manifest.models).known_references
    for api_key in secrets.api.keys:
        if api_key.allowed_models is None:
            continue
        unknown = [
            reference
            for reference in api_key.allowed_models
            if reference not in known
        ]
        if unknown:
            listed = ", ".join(repr(reference) for reference in unknown)
            raise ConfigError(
                f"API key {api_key.label!r} allows unknown model reference(s): {listed}"
            )


def _resolve_path(base: Path, path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def _prepare_state_directory(directory: Path) -> None:
    try:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "requests").mkdir(exist_ok=True)
        probe = directory / f".asr-write-check-{os.getpid()}"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise ConfigError(f"state directory {directory} is not writable: {exc}") from None
    if not os.access(directory, os.R_OK | os.W_OK | os.X_OK):
        raise ConfigError(f"state directory {directory} is not readable and writable")
