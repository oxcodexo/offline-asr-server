"""Shared TOML loading and validation-error formatting."""

from __future__ import annotations

import tomllib
from pathlib import Path

from pydantic import ValidationError


class TomlFileError(Exception):
    """A TOML file could not be read or parsed."""


def read_toml(
    path: Path, label: str, *, detailed_errors: bool = True
) -> dict[str, object]:
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise TomlFileError(f"cannot read {label} {path}: {exc}") from None
    try:
        data = tomllib.loads(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError:
        raise TomlFileError(f"cannot parse {label} {path}: invalid UTF-8") from None
    except tomllib.TOMLDecodeError as exc:
        if detailed_errors:
            raise TomlFileError(f"cannot parse {label} {path}: {exc}") from None
        raise TomlFileError(f"cannot parse {label} {path}: invalid TOML") from None
    return data


def format_validation_errors(exc: ValidationError) -> str:
    parts: list[str] = []
    for error in exc.errors(include_url=False, include_input=False):
        location = ".".join(str(part) for part in error["loc"]) or "<root>"
        parts.append(f"{location}: {error['msg']}")
    return "; ".join(parts)
