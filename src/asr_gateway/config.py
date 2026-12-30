"""File-based gateway configuration and secret loading."""

from __future__ import annotations

import hmac
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    ValidationError,
    field_validator,
    model_validator,
)

from asr_gateway.manifest import (
    Manifest,
    ManifestError,
    load_manifest,
    validate_model_reference,
)
from asr_gateway.toml_io import TomlFileError, format_validation_errors, read_toml
from asr_gateway.vad import (
    DEFAULT_MIN_SILENCE_DURATION_MS,
    DEFAULT_MIN_SPEECH_DURATION_MS,
    DEFAULT_SPEECH_PAD_MS,
    DEFAULT_THRESHOLD,
    VadParameters,
)
from asr_logging import register_secret

DEFAULT_RATE_LIMIT_PER_MINUTE = 60
DEFAULT_MAX_DURATION_SECONDS = 2 * 60 * 60
DEFAULT_MAX_BASE64_BYTES = 10 * 1024 * 1024
DEFAULT_JOB_RETENTION_SECONDS = 7 * 24 * 60 * 60
DEFAULT_JOB_CLEANUP_INTERVAL_SECONDS = 60.0
DEFAULT_URL_FETCH_TIMEOUT_SECONDS = 30.0
DEFAULT_URL_MAX_REDIRECTS = 0
DEFAULT_SYNC_MAX_WAIT_SECONDS = 300.0
DEFAULT_MAX_QUEUED_JOBS_PER_MODEL = 100
DEFAULT_STREAM_MAX_FRAME_BYTES = 64 * 1024
DEFAULT_STREAM_MAX_MESSAGE_BYTES = 16 * 1024
DEFAULT_STREAM_MAX_SESSION_DURATION_SECONDS = 300.0
DEFAULT_STREAM_MAX_CONCURRENT_SESSIONS = 16
DEFAULT_STREAM_MAX_UTTERANCE_SECONDS = 30.0
DEFAULT_STREAM_MAX_PENDING_UTTERANCES = 2
DEFAULT_STREAM_OUTGOING_QUEUE_SIZE = 32
DEFAULT_STREAM_MAX_BUFFERED_BYTES = 32 * 1024 * 1024


class ConfigError(Exception):
    """Raised when gateway configuration is missing or invalid."""


class ServerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="0.0.0.0", min_length=1)
    port: int = Field(default=8080, ge=1, le=65535)


class OpsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    host: str = Field(default="127.0.0.1", min_length=1)
    port: int = Field(default=9090, ge=1, le=65535)


class SupervisorClientSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: AnyHttpUrl | None = None
    request_timeout_seconds: float = Field(default=310.0, gt=0)
    health_timeout_seconds: float = Field(default=2.0, gt=0)

    @property
    def url(self) -> str | None:
        if self.base_url is None:
            return None
        return str(self.base_url).rstrip("/")


class StateSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    directory: Path


class LimitSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    sync_max_duration_seconds: float = Field(default=120.0, gt=0)
    sync_max_wait_seconds: float = Field(
        default=DEFAULT_SYNC_MAX_WAIT_SECONDS, gt=0
    )
    max_upload_bytes: int = Field(default=200 * 1024 * 1024, gt=0)
    max_duration_seconds: float = Field(default=DEFAULT_MAX_DURATION_SECONDS, gt=0)
    max_base64_bytes: int = Field(default=DEFAULT_MAX_BASE64_BYTES, gt=0)


class JobsSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    retention_seconds: float = Field(default=DEFAULT_JOB_RETENTION_SECONDS, gt=0)
    cleanup_interval_seconds: float = Field(
        default=DEFAULT_JOB_CLEANUP_INTERVAL_SECONDS, gt=0
    )
    max_queued_jobs_per_model: int = Field(
        default=DEFAULT_MAX_QUEUED_JOBS_PER_MODEL, ge=1
    )


class StreamingSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_frame_bytes: int = Field(default=DEFAULT_STREAM_MAX_FRAME_BYTES, gt=0)
    max_message_bytes: int = Field(default=DEFAULT_STREAM_MAX_MESSAGE_BYTES, gt=0)
    max_session_duration_seconds: float = Field(
        default=DEFAULT_STREAM_MAX_SESSION_DURATION_SECONDS, gt=0
    )
    max_concurrent_sessions: int = Field(
        default=DEFAULT_STREAM_MAX_CONCURRENT_SESSIONS, ge=1
    )
    max_utterance_seconds: float = Field(
        default=DEFAULT_STREAM_MAX_UTTERANCE_SECONDS, gt=0
    )
    max_pending_utterances: int = Field(
        default=DEFAULT_STREAM_MAX_PENDING_UTTERANCES, ge=1
    )
    outgoing_queue_size: int = Field(
        default=DEFAULT_STREAM_OUTGOING_QUEUE_SIZE, ge=1
    )
    max_buffered_bytes: int = Field(default=DEFAULT_STREAM_MAX_BUFFERED_BYTES, gt=0)


class UrlAllowlistEntry(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    scheme: Literal["http", "https"]
    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)

    @field_validator("host")
    @classmethod
    def normalize_host(cls, value: str) -> str:
        host = value.strip().lower()
        if not host:
            raise ValueError("URL allowlist host must not be empty")
        return host


def default_port_for_scheme(scheme: str) -> int:
    if scheme == "http":
        return 80
    if scheme == "https":
        return 443
    raise ValueError(f"unsupported URL scheme {scheme!r}; use http or https")


def _parse_allowlist_entry(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError("URL allowlist entry must not be empty")
        parsed = urlsplit(raw)
        scheme = parsed.scheme.lower()
        if scheme not in {"http", "https"}:
            raise ValueError(
                f"URL allowlist entry {value!r} must use an http or https scheme"
            )
        if parsed.username is not None or parsed.password is not None:
            raise ValueError(
                f"URL allowlist entry {value!r} must not include credentials"
            )
        if parsed.hostname is None:
            raise ValueError(f"URL allowlist entry {value!r} must include a host")
        if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
            raise ValueError(
                f"URL allowlist entry {value!r} must be an origin without a path, "
                "query, or fragment"
            )
        try:
            port = parsed.port
        except ValueError as exc:
            raise ValueError(f"URL allowlist entry {value!r} has an invalid port") from exc
        return {
            "scheme": scheme,
            "host": parsed.hostname,
            "port": port if port is not None else default_port_for_scheme(scheme),
        }
    if isinstance(value, Mapping):
        raw_map = dict(value)
        allowed_keys = {"scheme", "host", "port"}
        unknown = sorted(set(raw_map) - allowed_keys)
        if unknown:
            names = ", ".join(repr(name) for name in unknown)
            raise ValueError(f"URL allowlist entry has unknown field(s): {names}")
        if "scheme" not in raw_map or "host" not in raw_map:
            raise ValueError("URL allowlist entry requires scheme and host")
        raw_scheme = raw_map["scheme"]
        if not isinstance(raw_scheme, str):
            raise ValueError("URL allowlist entry scheme must be a string")
        scheme = raw_scheme.strip().lower()
        raw_host = raw_map["host"]
        if not isinstance(raw_host, str):
            raise ValueError("URL allowlist entry host must be a string")
        port = raw_map.get("port")
        if port is None:
            port = default_port_for_scheme(scheme)
        return {"scheme": scheme, "host": raw_host, "port": port}
    raise ValueError(
        "URL allowlist entries must be origin strings or { scheme, host, port } tables"
    )


class UrlFetchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    allowlist: list[UrlAllowlistEntry] = Field(default_factory=list)
    timeout_seconds: float = Field(default=DEFAULT_URL_FETCH_TIMEOUT_SECONDS, gt=0)
    max_redirects: int = Field(default=DEFAULT_URL_MAX_REDIRECTS, ge=0)

    @field_validator("allowlist", mode="before")
    @classmethod
    def parse_allowlist(cls, value: Any) -> list[Any]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("URL allowlist must be a list of entries")
        return [_parse_allowlist_entry(item) for item in value]

    def allows_origin(self, scheme: str, host: str, port: int) -> bool:
        normalized_scheme = scheme.lower()
        normalized_host = host.lower()
        return any(
            entry.scheme == normalized_scheme
            and entry.host == normalized_host
            and entry.port == port
            for entry in self.allowlist
        )


class WorkerSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_timeout_seconds: float = Field(default=300.0, gt=0)


class ManifestSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path
    models_dir: Path | None = None


class VadSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_path: Path | None = None
    threshold: float = Field(default=DEFAULT_THRESHOLD, gt=0, lt=1)
    min_speech_duration_ms: int = Field(default=DEFAULT_MIN_SPEECH_DURATION_MS, ge=0)
    min_silence_duration_ms: int = Field(default=DEFAULT_MIN_SILENCE_DURATION_MS, ge=0)
    speech_pad_ms: int = Field(default=DEFAULT_SPEECH_PAD_MS, ge=0)

    def parameters(self) -> VadParameters:
        return VadParameters(
            threshold=self.threshold,
            min_speech_duration_ms=self.min_speech_duration_ms,
            min_silence_duration_ms=self.min_silence_duration_ms,
            speech_pad_ms=self.speech_pad_ms,
        )


class AdminSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cookie_secure: bool = False
    trusted_proxies: list[str] = Field(default_factory=list)
    session_idle_seconds: float = Field(default=1800.0, gt=0)
    session_absolute_seconds: float = Field(default=28800.0, gt=0)
    login_max_failures: int = Field(default=5, ge=1)
    login_window_seconds: float = Field(default=900.0, gt=0)
    audit_retention_days: int = Field(default=90, ge=1)
    audit_max_rows: int = Field(default=10000, ge=100)


class GatewaySettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    server: ServerSettings = Field(default_factory=ServerSettings)
    ops: OpsSettings = Field(default_factory=OpsSettings)
    state: StateSettings
    limits: LimitSettings = Field(default_factory=LimitSettings)
    worker: WorkerSettings = Field(default_factory=WorkerSettings)
    supervisor: SupervisorClientSettings = Field(default_factory=SupervisorClientSettings)
    jobs: JobsSettings = Field(default_factory=JobsSettings)
    streaming: StreamingSettings = Field(default_factory=StreamingSettings)
    url_fetch: UrlFetchSettings = Field(default_factory=UrlFetchSettings)
    vad: VadSettings = Field(default_factory=VadSettings)
    admin: AdminSettings = Field(default_factory=AdminSettings)
    expose_docs: bool = False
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
        return [
            validate_model_reference(value, label="allowed model")
            for value in values
        ]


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


class AdminSecrets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    label: str = Field(default="admin", min_length=1)
    key: SecretStr

    @field_validator("key")
    @classmethod
    def key_must_not_be_empty(cls, value: SecretStr) -> SecretStr:
        if not value.get_secret_value():
            raise ValueError("admin key must not be empty")
        return value


class Secrets(BaseModel):
    model_config = ConfigDict(extra="forbid")

    api: ApiSecrets
    worker: WorkerSecrets
    admin: AdminSecrets | None = None


@dataclass(frozen=True)
class ApiPrincipal:
    label: str
    allowed_models: frozenset[str] | None = None
    rate_limit_per_minute: int = DEFAULT_RATE_LIMIT_PER_MINUTE
    key_id: str | None = None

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

    def authenticate_admin(self, presented_key: str) -> ApiPrincipal | None:
        admin = self.secrets.admin
        if admin is None:
            return None
        presented = presented_key.encode("utf-8")
        configured = admin.key.get_secret_value().encode("utf-8")
        if not hmac.compare_digest(configured, presented):
            return None
        return ApiPrincipal(label=admin.label)

    @property
    def admin_configured(self) -> bool:
        return self.secrets.admin is not None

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
    register_secrets_values(secrets)

    config_directory = config_path.parent
    gateway.state.directory = _resolve_path(config_directory, gateway.state.directory)
    gateway.manifest.path = _resolve_path(config_directory, gateway.manifest.path)
    if gateway.manifest.models_dir is not None:
        gateway.manifest.models_dir = _resolve_path(
            config_directory, gateway.manifest.models_dir
        )
    if gateway.vad.model_path is not None:
        gateway.vad.model_path = _resolve_path(config_directory, gateway.vad.model_path)
        if not gateway.vad.model_path.is_file():
            raise ConfigError(
                f"VAD model file does not exist: {gateway.vad.model_path}"
            )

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


def register_secrets_values(secrets: Secrets) -> None:
    """Register gateway secret values so JSON log formatting scrubs them."""

    for api_key in secrets.api.keys:
        register_secret(api_key.key.get_secret_value())
    if secrets.admin is not None:
        register_secret(secrets.admin.key.get_secret_value())
    register_secret(secrets.worker.internal_token.get_secret_value())


def _validate_api_key_allowlists(secrets: Secrets, manifest: Manifest) -> None:
    known = manifest.known_references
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
        (directory / "jobs").mkdir(exist_ok=True)
        probe = directory / f".asr-write-check-{os.getpid()}"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        raise ConfigError(f"state directory {directory} is not writable: {exc}") from None
    if not os.access(directory, os.R_OK | os.W_OK | os.X_OK):
        raise ConfigError(f"state directory {directory} is not readable and writable")
