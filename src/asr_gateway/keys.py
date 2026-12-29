"""Managed API keys: creation, verification, rotation, and revocation."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from asr_gateway.config import ApiKeySettings, ApiPrincipal
from asr_gateway.control_store import ApiKeyRecord, ControlStore

KEY_PREFIX = "asr"
DEFAULT_KEY_RATE_LIMIT = 60
DEFAULT_ROTATION_GRACE_SECONDS = 24 * 60 * 60
MAX_ROTATION_GRACE_SECONDS = 7 * 24 * 60 * 60
_PUBLIC_ID_CHARS = 12
_KEY_PATTERN = re.compile(r"^asr_([0-9a-f]{12})_([A-Za-z0-9_-]+)$")


class _Unset:
    pass


_UNSET = _Unset()


class KeyError_(Exception):
    """A key operation failed validation."""

    def __init__(self, message: str, *, code: str = "invalid_key") -> None:
        super().__init__(message)
        self.message = message
        self.code = code


@dataclass(frozen=True)
class AuthResult:
    principal: ApiPrincipal
    record: ApiKeyRecord
    expired: bool = False


@dataclass(frozen=True)
class LegacyImportResult:
    imported: list[tuple[str, str]]  # (label, key_id)
    notice: dict[str, Any] | None


def hash_key(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def format_key(public_id: str, secret_value: str) -> str:
    return f"{KEY_PREFIX}_{public_id}_{secret_value}"


def _masked_prefix(token: str) -> str:
    if token.startswith(f"{KEY_PREFIX}_"):
        match = _KEY_PATTERN.match(token)
        if match is not None:
            return f"{KEY_PREFIX}_{match.group(1)}_"
    return token[: min(6, max(0, len(token) - 4))]


def parse_expiry(value: Any) -> float | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        raise KeyError_("expires_at must be an ISO-8601 UTC timestamp or epoch seconds")
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if raw.isdigit():
            return float(raw)
        try:
            normalized = raw.replace("Z", "+00:00")
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            raise KeyError_(
                "expires_at must be an ISO-8601 UTC timestamp or epoch seconds"
            ) from None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return parsed.astimezone(UTC).timestamp()
    raise KeyError_("expires_at must be an ISO-8601 UTC timestamp or epoch seconds")


class KeyService:
    def __init__(
        self,
        store: ControlStore,
        *,
        clock: Callable[[], float],
        canonicalize_models: Callable[[list[str] | None], list[str] | None],
        on_expired: Callable[[ApiKeyRecord], None] | None = None,
    ) -> None:
        self._store = store
        self._clock = clock
        self._canonicalize_models = canonicalize_models
        self._on_expired = on_expired

    def set_on_expired(self, callback: Callable[[ApiKeyRecord], None] | None) -> None:
        self._on_expired = callback

    @property
    def store(self) -> ControlStore:
        return self._store

    # -- legacy import ----------------------------------------------------

    def import_legacy_keys(
        self,
        legacy_keys: list[ApiKeySettings],
        *,
        now: float | None = None,
        audit: Callable[..., None] | None = None,
    ) -> LegacyImportResult:
        timestamp = self._clock() if now is None else now
        if self._store.get_meta("legacy_keys_imported_at") is not None:
            if legacy_keys and self._store.key_count() > 0:
                self._store.set_meta(
                    "legacy_keys_ignored_notice",
                    str(int(timestamp)),
                )
            return LegacyImportResult(imported=[], notice=None)
        imported: list[tuple[str, str]] = []
        if self._store.key_count() == 0:
            for entry in legacy_keys:
                raw_key = entry.key.get_secret_value()
                key_id = secrets.token_hex(_PUBLIC_ID_CHARS // 2)
                while self._store.get_key(key_id) is not None:
                    key_id = secrets.token_hex(_PUBLIC_ID_CHARS // 2)
                try:
                    allowed = self._canonicalize_models(entry.allowed_models)
                except ValueError as exc:
                    raise KeyError_(str(exc), code="invalid_model") from None
                self._store.insert_key(
                    key_id=key_id,
                    label=entry.label,
                    key_hash=hash_key(raw_key),
                    prefix=_masked_prefix(raw_key),
                    last4=raw_key[-4:] if len(raw_key) >= 4 else raw_key,
                    allowed_models=allowed,
                    rate_limit_per_minute=entry.rate_limit_per_minute,
                    expires_at=None,
                    created_at=timestamp,
                    created_by="legacy-secrets",
                    source="legacy",
                )
                imported.append((entry.label, key_id))
        self._store.set_meta("legacy_keys_imported_at", str(timestamp))
        self._store.set_meta("legacy_keys_imported_count", str(len(imported)))
        notice: dict[str, Any] | None = None
        if imported:
            notice = {
                "kind": "legacy_keys_imported",
                "count": len(imported),
                "at": timestamp,
                "acknowledged": False,
            }
            self._store.set_meta("legacy_import_notice", _json(notice))
        if audit is not None:
            audit(
                action="keys.legacy_import",
                target=None,
                outcome="success",
                detail={"imported": len(imported)},
            )
        return LegacyImportResult(imported=imported, notice=notice)

    # -- authentication ---------------------------------------------------

    def authenticate(self, token: str, *, now: float | None = None) -> AuthResult | None:
        timestamp = self._clock() if now is None else now
        token_hash = hash_key(token)
        for record in self._store.list_keys():
            matches_current = hmac.compare_digest(record.key_hash, token_hash)
            matches_previous = (
                record.previous_key_hash is not None
                and hmac.compare_digest(record.previous_key_hash, token_hash)
            )
            if not (matches_current or matches_previous):
                continue
            if record.revoked_at is not None:
                return None
            if record.is_expired(timestamp):
                if record.expiry_audited_at is None:
                    self._store.update_key(
                        record.id, expiry_audited_at=timestamp
                    )
                    if self._on_expired is not None:
                        self._on_expired(record)
                return AuthResult(
                    principal=ApiPrincipal(label=record.label),
                    record=record,
                    expired=True,
                )
            if matches_previous and (
                record.previous_valid_until is None
                or record.previous_valid_until <= timestamp
            ):
                return None
            if (
                matches_current
                and record.previous_key_hash is not None
                and record.previous_valid_until is not None
                and record.previous_valid_until <= timestamp
            ):
                # Grace window expired; clear stale previous material lazily.
                self._store.update_key(
                    record.id,
                    previous_key_hash=None,
                    previous_prefix=None,
                    previous_last4=None,
                    previous_valid_until=None,
                )
            if record.last_used_at is None or timestamp - record.last_used_at >= 1.0:
                self._store.update_key(record.id, last_used_at=timestamp)
            allowed = (
                None
                if record.allowed_models is None
                else frozenset(record.allowed_models)
            )
            return AuthResult(
                principal=ApiPrincipal(
                    label=record.label,
                    allowed_models=allowed,
                    rate_limit_per_minute=record.rate_limit_per_minute,
                    key_id=record.id,
                ),
                record=record,
            )
        return None

    def audit_expired(self, *, now: float | None = None) -> list[ApiKeyRecord]:
        """Audit each newly expired key exactly once."""

        timestamp = self._clock() if now is None else now
        expired: list[ApiKeyRecord] = []
        for record in self._store.list_keys():
            if record.revoked_at is not None:
                continue
            if record.expires_at is None or record.expires_at > timestamp:
                continue
            if record.expiry_audited_at is not None:
                continue
            self._store.update_key(record.id, expiry_audited_at=timestamp)
            expired.append(record)
            if self._on_expired is not None:
                self._on_expired(record)
        return expired

    # -- management -------------------------------------------------------

    def create(
        self,
        *,
        label: Any,
        allowed_models: Any = None,
        rate_limit_per_minute: Any = None,
        expires_at: Any = None,
        actor_label: str | None = None,
        source: str = "admin",
    ) -> tuple[ApiKeyRecord, str]:
        now = self._clock()
        clean_label = _validate_label(label)
        try:
            allowed = self._canonicalize_models(
                _parse_allowed_models(allowed_models)
            )
        except ValueError as exc:
            raise KeyError_(str(exc), code="invalid_model") from None
        rate_limit = _validate_rate_limit(rate_limit_per_minute)
        expiry = parse_expiry(expires_at)
        if expiry is not None and expiry <= now:
            raise KeyError_("expires_at must be in the future")
        public_id = secrets.token_hex(_PUBLIC_ID_CHARS // 2)
        secret_value = secrets.token_urlsafe(32)
        token = format_key(public_id, secret_value)
        record = self._store.insert_key(
            key_id=public_id,
            label=clean_label,
            key_hash=hash_key(token),
            prefix=f"{KEY_PREFIX}_{public_id}_",
            last4=secret_value[-4:],
            allowed_models=allowed,
            rate_limit_per_minute=rate_limit,
            expires_at=expiry,
            created_at=now,
            created_by=actor_label,
            source=source,
        )
        return record, token

    def edit(
        self,
        key_id: str,
        *,
        label: Any = _UNSET,
        allowed_models: Any = _UNSET,
        rate_limit_per_minute: Any = _UNSET,
        expires_at: Any = _UNSET,
        actor_label: str | None = None,
    ) -> ApiKeyRecord:
        record = self._require_key(key_id)
        if record.revoked_at is not None:
            raise KeyError_("revoked API keys cannot be edited", code="key_revoked")
        fields: dict[str, Any] = {}
        now = self._clock()
        if not isinstance(label, _Unset):
            fields["label"] = _validate_label(label)
        if not isinstance(allowed_models, _Unset):
            try:
                canonical = self._canonicalize_models(
                    _parse_allowed_models(allowed_models)
                )
            except ValueError as exc:
                raise KeyError_(str(exc), code="invalid_model") from None
            fields["allowed_models_json"] = _json(canonical)
        if not isinstance(rate_limit_per_minute, _Unset):
            fields["rate_limit_per_minute"] = _validate_rate_limit(rate_limit_per_minute)
        if not isinstance(expires_at, _Unset):
            expiry = parse_expiry(expires_at)
            if expiry is not None and expiry <= now:
                raise KeyError_("expires_at must be in the future")
            fields["expires_at"] = expiry
        if fields:
            fields["updated_at"] = now
            updated = self._store.update_key(key_id, **fields)
            if updated is None:
                raise KeyError_("API key not found", code="key_not_found")
            return updated
        return record

    def rotate(
        self,
        key_id: str,
        *,
        grace_seconds: Any = DEFAULT_ROTATION_GRACE_SECONDS,
        actor_label: str | None = None,
    ) -> tuple[ApiKeyRecord, str]:
        record = self._require_key(key_id)
        if record.revoked_at is not None:
            raise KeyError_("revoked API keys cannot be rotated", code="key_revoked")
        grace = _validate_grace(grace_seconds)
        now = self._clock()
        secret_value = secrets.token_urlsafe(32)
        # Rotated keys keep the same public ID.
        public_id = (
            record.id
            if re.fullmatch(r"[0-9a-f]{12}", record.id)
            else secrets.token_hex(_PUBLIC_ID_CHARS // 2)
        )
        token = format_key(public_id, secret_value)
        fields: dict[str, Any] = {
            "key_hash": hash_key(token),
            "prefix": f"{KEY_PREFIX}_{public_id}_",
            "last4": secret_value[-4:],
            "rotated_at": now,
            "updated_at": now,
        }
        if grace > 0:
            fields["previous_key_hash"] = record.key_hash
            fields["previous_prefix"] = record.prefix
            fields["previous_last4"] = record.last4
            fields["previous_valid_until"] = now + grace
        else:
            fields["previous_key_hash"] = None
            fields["previous_prefix"] = None
            fields["previous_last4"] = None
            fields["previous_valid_until"] = now
        updated = self._store.update_key(key_id, **fields)
        if updated is None:
            raise KeyError_("API key not found", code="key_not_found")
        return updated, token

    def revoke_rotation(self, key_id: str) -> ApiKeyRecord:
        self._require_key(key_id)
        now = self._clock()
        updated = self._store.update_key(
            key_id,
            previous_key_hash=None,
            previous_prefix=None,
            previous_last4=None,
            previous_valid_until=now,
            updated_at=now,
        )
        if updated is None:
            raise KeyError_("API key not found", code="key_not_found")
        return updated

    def revoke(
        self,
        key_id: str,
        *,
        actor_label: str | None = None,
        reason: str | None = None,
    ) -> ApiKeyRecord:
        record = self._require_key(key_id)
        if record.revoked_at is not None:
            return record
        now = self._clock()
        updated = self._store.update_key(
            key_id,
            revoked_at=now,
            revoked_by=actor_label,
            revocation_reason=reason,
            previous_key_hash=None,
            previous_prefix=None,
            previous_last4=None,
            previous_valid_until=now,
            updated_at=now,
        )
        if updated is None:
            raise KeyError_("API key not found", code="key_not_found")
        return updated

    def list(self) -> list[ApiKeyRecord]:
        return self._store.list_keys()

    def get(self, key_id: str) -> ApiKeyRecord:
        return self._require_key(key_id)

    def _require_key(self, key_id: str) -> ApiKeyRecord:
        record = self._store.get_key(key_id)
        if record is None:
            raise KeyError_("API key not found", code="key_not_found")
        return record


def _json(value: Any) -> str:
    import json

    return json.dumps(value, separators=(",", ":"))


def _validate_label(value: Any) -> str:
    if not isinstance(value, str):
        raise KeyError_("label is required")
    label = value.strip()
    if not label:
        raise KeyError_("label must not be empty")
    if len(label) > 100:
        raise KeyError_("label must be at most 100 characters")
    return label


def _parse_allowed_models(value: Any) -> list[str] | None:
    if value is None:
        return None
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise KeyError_("allowed_models must be a list of model IDs or null")
    cleaned = [item.strip() for item in value if item.strip()]
    return list(dict.fromkeys(cleaned))


def _validate_rate_limit(value: Any) -> int:
    if value is None:
        return DEFAULT_KEY_RATE_LIMIT
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise KeyError_("rate_limit_per_minute must be a positive integer")
    return int(value)


def _validate_grace(value: Any) -> int:
    if value is None:
        return DEFAULT_ROTATION_GRACE_SECONDS
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise KeyError_("grace_seconds must be an integer number of seconds")
    if value < 0 or value > MAX_ROTATION_GRACE_SECONDS:
        raise KeyError_(
            "grace_seconds must be between 0 and "
            f"{MAX_ROTATION_GRACE_SECONDS} seconds"
        )
    return int(value)


__all__ = [
    "AuthResult",
    "DEFAULT_KEY_RATE_LIMIT",
    "DEFAULT_ROTATION_GRACE_SECONDS",
    "KeyError_",
    "KeyService",
    "LegacyImportResult",
    "MAX_ROTATION_GRACE_SECONDS",
    "format_key",
    "hash_key",
    "parse_expiry",
]
