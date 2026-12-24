"""Small standard-library helpers shared by the offline deployment tooling."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import subprocess
import tomllib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class DeploymentError(Exception):
    """An offline deployment operation failed with an actionable message."""


@dataclass(frozen=True)
class CommandResult:
    """Result of one captured subprocess invocation."""

    returncode: int
    stdout: str = ""
    stderr: str = ""

    @property
    def detail(self) -> str:
        """Return a bounded human-readable diagnostic for failures."""

        text = self.stderr.strip() or self.stdout.strip()
        if len(text) > 800:
            return text[:800] + "..."
        return text


CommandRunner = Callable[[Sequence[str]], CommandResult]


def run_command(
    args: Sequence[str],
    *,
    timeout: float | None = 300.0,
    input_text: str | None = None,
) -> CommandResult:
    """Run a command with captured output and a clear missing-binary diagnostic."""

    try:
        completed = subprocess.run(
            list(args),
            input=input_text,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return CommandResult(127, "", f"{args[0]}: command not found")
    except subprocess.TimeoutExpired:
        return CommandResult(
            124, "", f"{' '.join(str(arg) for arg in args[:4])} timed out after {timeout}s"
        )
    except OSError as exc:
        return CommandResult(126, "", f"cannot run {args[0]}: {exc}")
    return CommandResult(completed.returncode, completed.stdout, completed.stderr)


def sha256_file(path: Path) -> str:
    """Compute a SHA-256 digest without loading large image archives into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def format_bytes(value: int) -> str:
    """Format a byte count with binary units for operator-facing summaries."""

    amount = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if abs(amount) < 1024.0 or unit == "TiB":
            if unit == "B":
                return f"{int(amount)} {unit}"
            return f"{amount:.1f} {unit}"
        amount /= 1024.0
    return f"{value} B"


def copy_file(source: Path, destination: Path, *, mode: int | None = None) -> None:
    """Copy one regular file, creating parent directories."""

    if not source.is_file():
        raise DeploymentError(f"required source file is missing: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, destination)
    if mode is not None:
        os.chmod(destination, mode)


def load_toml_file(path: Path, label: str) -> dict[str, Any]:
    """Parse a TOML file, raising DeploymentError with an actionable path label."""

    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise DeploymentError(f"cannot read {label} {path}: {exc}") from None
    try:
        parsed = tomllib.loads(raw_bytes.decode("utf-8"))
    except UnicodeDecodeError:
        raise DeploymentError(f"cannot parse {label} {path}: invalid UTF-8") from None
    except tomllib.TOMLDecodeError as exc:
        raise DeploymentError(f"cannot parse {label} {path}: {exc}") from None
    if not isinstance(parsed, dict):
        raise DeploymentError(f"cannot parse {label} {path}: root must be a table")
    return parsed


def mode_string(st_mode: int) -> str:
    """Return an octal permission string such as 0600."""

    return f"{stat.S_IMODE(st_mode):04o}"
