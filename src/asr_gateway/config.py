"""File-based gateway configuration and secret loading."""

from __future__ import annotations

import hmac
import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError

from asr_gateway.manifest import Manifest, ManifestError, load_manifest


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


class ApiSecrets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    keys: list[ApiKeySettings] = Field(min_length=1)


class WorkerSecrets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    internal_token: SecretStr


class Secrets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api: ApiSecrets
    worker: WorkerSecrets


@dataclass(frozen=True)
class ApiPrincipal:
    label: str


@dataclass(frozen=True)
class Settings:
    gateway: GatewaySettings
    secrets: Secrets = field(repr=False)
    manifest: Manifest
    config_path: Path
    secrets_path: Path
    state_directory: Path

    def authenticate(self, presented_key: str) -> ApiPrincipal | None:
        presented = presented_key.encode("utf-8")
        for api_key in self.secrets.api.keys:
            if hmac.compare_digest(api_key.key.get_secret_value().encode("utf-8"), presented):
                return ApiPrincipal(label=api_key.label)
        return None

    @property
    def internal_token(self) -> str:
        return self.secrets.worker.internal_token.get_secret_value()


def load_settings(config_path: Path, secrets_path: Path) -> Settings:
    config_path = config_path.resolve()
    secrets_path = secrets_path.resolve()

    raw_config = _read_toml(config_path, "configuration")
    try:
        gateway = GatewaySettings.model_validate(raw_config)
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration {config_path}: {_format_errors(exc)}") from None

    raw_secrets = _read_toml(secrets_path, "secrets", detailed_errors=False)
    try:
        secrets = Secrets.model_validate(raw_secrets)
    except ValidationError as exc:
        raise ConfigError(f"invalid secrets file {secrets_path}: {_format_errors(exc)}") from None

    config_directory = config_path.parent
    gateway.state.directory = _resolve_path(config_directory, gateway.state.directory)
    gateway.manifest.path = _resolve_path(config_directory, gateway.manifest.path)

    _validate_api_keys(secrets)
    _validate_internal_token(secrets)

    try:
        manifest = load_manifest(gateway.manifest.path)
    except ManifestError as exc:
        raise ConfigError(str(exc)) from None

    state_directory = gateway.state.directory
    _prepare_state_directory(state_directory)

    return Settings(
        gateway=gateway,
        secrets=secrets,
        manifest=manifest,
        config_path=config_path,
        secrets_path=secrets_path,
        state_directory=state_directory,
    )


def _read_toml(path: Path, label: str, *, detailed_errors: bool = True) -> dict[str, object]:
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"cannot read {label} file {path}: {exc}") from None
    try:
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError:
        raise ConfigError(f"cannot parse {label} file {path}: invalid UTF-8") from None
    except tomllib.TOMLDecodeError as exc:
        if detailed_errors:
            raise ConfigError(f"cannot parse {label} file {path}: {exc}") from None
        raise ConfigError(f"cannot parse {label} file {path}: invalid TOML") from None
    return data


def _format_errors(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors(include_url=False, include_input=False):
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)


def _resolve_path(base: Path, path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()


def _validate_api_keys(secrets: Secrets) -> None:
    labels: set[str] = set()
    keys: list[tuple[str, str]] = []
    for api_key in secrets.api.keys:
        if api_key.label in labels:
            raise ConfigError(f"duplicate API key label: {api_key.label!r}")
        labels.add(api_key.label)
        value = api_key.key.get_secret_value()
        if not value:
            raise ConfigError(f"API key {api_key.label!r} must not be empty")
        keys.append((api_key.label, value))

    for index, (label, value) in enumerate(keys):
        for other_label, other_value in keys[index + 1 :]:
            if hmac.compare_digest(value.encode("utf-8"), other_value.encode("utf-8")):
                raise ConfigError(
                    f"API keys {label!r} and {other_label!r} have the same value"
                )


def _validate_internal_token(secrets: Secrets) -> None:
    if not secrets.worker.internal_token.get_secret_value():
        raise ConfigError("worker.internal_token must not be empty")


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
