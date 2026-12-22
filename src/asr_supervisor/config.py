"""File-based configuration for the supervisor."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Self

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from asr_gateway.manifest import ADAPTERS, Manifest, ManifestError, load_manifest
from asr_gateway.toml_io import TomlFileError, format_validation_errors, read_toml

DEFAULT_SUPERVISOR_HOST = "0.0.0.0"
DEFAULT_SUPERVISOR_PORT = 9100
DEFAULT_STACK_ID = "stt-server"
DEFAULT_NETWORK = "asr_internal"
DEFAULT_WORKER_PORT = 9002
DEFAULT_WORKER_HOST = "0.0.0.0"
DEFAULT_STARTUP_TIMEOUT_SECONDS = 300.0
DEFAULT_HEALTH_POLL_INTERVAL_SECONDS = 0.5
DEFAULT_HEALTH_CHECK_INTERVAL_SECONDS = 10.0
DEFAULT_HEALTH_FAILURES_BEFORE_RECREATE = 3
DEFAULT_IDLE_CHECK_INTERVAL_SECONDS = 5.0
DEFAULT_STOP_TIMEOUT_SECONDS = 10.0
DEFAULT_LEASE_TTL_SECONDS = 900.0
DEFAULT_REQUEST_TIMEOUT_SECONDS = 5.0

# The allowlist maps manifest adapters to pinned runtime images. Operators can
# override these tags in [docker.images]; an adapter must be present here before
# a worker for an enabled model can be created.
DEFAULT_ADAPTER_IMAGES: dict[str, str] = {
    "fake": "asr/worker-fake:0.1.0",
    "fihria": "asr/worker-qwen-hf:0.1.0",
    "moulsot": "asr/worker-qwen-hf:0.1.0",
    "voxtral-vllm": "asr/worker-vllm:0.35.0",
    "voxtral-realtime": "asr/worker-transformers5:0.1.0",
    "hf-generic": "asr/worker-transformers5:0.1.0",
}


class ConfigError(Exception):
    """Raised when supervisor configuration is missing or invalid."""


class SupervisorServerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(default=DEFAULT_SUPERVISOR_HOST, min_length=1)
    port: int = Field(default=DEFAULT_SUPERVISOR_PORT, ge=1, le=65535)


class DockerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    socket_path: Path = Path("/var/run/docker.sock")
    network: str = Field(default=DEFAULT_NETWORK, min_length=1)
    stack_id: str = Field(default=DEFAULT_STACK_ID, min_length=1)
    worker_port: int = Field(default=DEFAULT_WORKER_PORT, ge=1, le=65535)
    worker_host: str = Field(default=DEFAULT_WORKER_HOST, min_length=1)
    startup_timeout_seconds: float = Field(
        default=DEFAULT_STARTUP_TIMEOUT_SECONDS,
        gt=0,
        validation_alias=AliasChoices(
            "startup_timeout_seconds", "worker_startup_timeout_seconds"
        ),
    )
    health_poll_interval_seconds: float = Field(default=DEFAULT_HEALTH_POLL_INTERVAL_SECONDS, gt=0)
    health_check_interval_seconds: float = Field(
        default=DEFAULT_HEALTH_CHECK_INTERVAL_SECONDS, gt=0
    )
    health_failures_before_recreate: int = Field(
        default=DEFAULT_HEALTH_FAILURES_BEFORE_RECREATE, ge=1
    )
    idle_check_interval_seconds: float = Field(default=DEFAULT_IDLE_CHECK_INTERVAL_SECONDS, gt=0)
    stop_timeout_seconds: float = Field(default=DEFAULT_STOP_TIMEOUT_SECONDS, ge=0)
    lease_ttl_seconds: float = Field(default=DEFAULT_LEASE_TTL_SECONDS, gt=0)
    request_timeout_seconds: float = Field(default=DEFAULT_REQUEST_TIMEOUT_SECONDS, gt=0)
    images: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_ADAPTER_IMAGES))

    @field_validator("images")
    @classmethod
    def validate_images(cls, value: dict[str, str]) -> dict[str, str]:
        unknown = sorted(set(value) - set(ADAPTERS))
        if unknown:
            known = ", ".join(sorted(ADAPTERS))
            names = ", ".join(repr(name) for name in unknown)
            raise ValueError(f"unknown image allowlist adapter(s) {names}; known: {known}")
        cleaned: dict[str, str] = {}
        for adapter, image in value.items():
            stripped = image.strip()
            if not stripped:
                raise ValueError(f"image allowlist entry for {adapter!r} must not be empty")
            if stripped.endswith(":latest"):
                raise ValueError(
                    f"image allowlist entry for {adapter!r} must be pinned, not :latest"
                )
            last_segment = stripped.rsplit("/", 1)[-1]
            if "@" not in last_segment and ":" not in last_segment:
                raise ValueError(
                    f"image allowlist entry for {adapter!r} must include a pinned tag or digest"
                )
            cleaned[adapter] = stripped
        return cleaned


class ManifestSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path


class StateSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: Path


class SupervisorSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: SupervisorServerSettings = Field(default_factory=SupervisorServerSettings)
    docker: DockerSettings = Field(default_factory=DockerSettings)
    manifest: ManifestSettings
    state: StateSettings

    def image_for_adapter(self, adapter: str) -> str | None:
        return self.docker.images.get(adapter)


class _WorkerSecret(BaseModel):
    model_config = ConfigDict(extra="forbid")

    internal_token: SecretStr

    @field_validator("internal_token")
    @classmethod
    def token_must_not_be_empty(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value():
            raise ValueError("worker.internal_token must not be empty")
        return value


class SupervisorSecrets(BaseModel):
    model_config = ConfigDict(extra="ignore")

    worker: _WorkerSecret

    @model_validator(mode="after")
    def _noop(self) -> Self:
        return self


@dataclass(frozen=True)
class SupervisorConfig:
    settings: SupervisorSettings
    manifest: Manifest
    internal_token: str = field(repr=False)
    state_directory: Path


def load_supervisor_config(config_path: Path, secrets_path: Path) -> SupervisorConfig:
    config_path = config_path.resolve()
    secrets_path = secrets_path.resolve()

    try:
        raw_config = read_toml(config_path, "supervisor configuration file")
    except TomlFileError as exc:
        raise ConfigError(str(exc)) from None
    try:
        settings = SupervisorSettings.model_validate(raw_config)
    except ValidationError as exc:
        raise ConfigError(
            f"invalid supervisor configuration {config_path}: {format_validation_errors(exc)}"
        ) from None

    try:
        raw_secrets = read_toml(secrets_path, "secrets file", detailed_errors=False)
    except TomlFileError as exc:
        raise ConfigError(str(exc)) from None
    try:
        secrets = SupervisorSecrets.model_validate(raw_secrets)
    except ValidationError as exc:
        raise ConfigError(
            f"invalid secrets file {secrets_path}: {format_validation_errors(exc)}"
        ) from None

    config_directory = config_path.parent
    settings.manifest.path = _resolve_path(config_directory, settings.manifest.path)
    settings.state.directory = _resolve_path(config_directory, settings.state.directory)

    try:
        manifest = load_manifest(settings.manifest.path)
    except ManifestError as exc:
        raise ConfigError(str(exc)) from None

    _validate_enabled_images(settings, manifest)
    _validate_state_directory(settings.state.directory)

    return SupervisorConfig(
        settings=settings,
        manifest=manifest,
        internal_token=secrets.worker.internal_token.get_secret_value(),
        state_directory=settings.state.directory,
    )


def _validate_enabled_images(settings: SupervisorSettings, manifest: Manifest) -> None:
    for entry in manifest.models:
        if not entry.enabled:
            continue
        if settings.image_for_adapter(entry.adapter) is None:
            raise ConfigError(
                f"enabled model {entry.id!r} uses adapter {entry.adapter!r}, "
                "which has no image in the supervisor [docker.images] allowlist"
            )


def _validate_state_directory(directory: Path) -> None:
    if not directory.is_dir():
        raise ConfigError(f"state directory does not exist: {directory}")


def _resolve_path(base: Path, path: Path) -> Path:
    path = path.expanduser()
    if path.is_absolute():
        return path
    return (base / path).resolve()
