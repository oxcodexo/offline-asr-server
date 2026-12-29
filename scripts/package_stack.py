#!/usr/bin/env python3
"""Build the minimal code-only ``asr-server`` stack package.

The package expects Docker images and model snapshots to already exist on the
air-gapped host. It ships only the launcher, canonical ``stack.toml``,
template configs, an empty ``models/`` directory, and a pre-created
``config/secrets.toml`` (preserved across rebuilds).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import os
import secrets
import shutil
import sys
import tarfile
import tomllib
from collections.abc import Sequence
from pathlib import Path

sys.dont_write_bytecode = True

ROOT = Path(__file__).resolve().parents[1]
SOURCE_FILES = {
    "launch_stack.py": ROOT / "scripts" / "launch_stack.py",
    "stack.toml": ROOT / "stack.toml",
    "templates/gateway.toml": ROOT / "templates" / "gateway.toml",
    "templates/supervisor.toml": ROOT / "templates" / "supervisor.toml",
    "templates/models.toml": ROOT / "templates" / "models.toml",
    "templates/compose.runtime.yaml": ROOT / "templates" / "compose.runtime.yaml",
}
PACKAGE_NAME = "asr-server"
DEFAULT_OUTPUT = ROOT / "dist" / "asr-stack" / PACKAGE_NAME


class PackageError(Exception):
    """The minimal stack package could not be built."""


def _check_regular_source(path: Path, label: str) -> None:
    if path.is_symlink():
        raise PackageError(f"{label} must not be a symlink: {path}")
    if not path.is_file():
        raise PackageError(f"missing required source {label}: {path}")


def _generated_secrets() -> str:
    api_key = secrets.token_urlsafe(48)
    worker_token = secrets.token_urlsafe(48)
    admin_key = secrets.token_urlsafe(48)
    return (
        "# Generated for this offline package. Keep private (0600).\n"
        "# Add or edit API keys in [api].keys before first launch.\n"
        "[api]\n"
        "keys = [\n"
        f'  {{ label = "default", key = "{api_key}" }},\n'
        "]\n\n"
        "[worker]\n"
        f'internal_token = "{worker_token}"\n\n'
        "[admin]\n"
        'label = "admin"\n'
        f'key = "{admin_key}"\n'
    )


def _validate_secrets(text: str, label: str) -> None:
    try:
        document = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise PackageError(f"{label} is invalid TOML: {exc}") from None
    api = document.get("api")
    keys = api.get("keys") if isinstance(api, dict) else None
    if not isinstance(keys, list) or not keys:
        raise PackageError(f"{label} must contain at least one [api].keys entry")
    worker = document.get("worker")
    token = worker.get("internal_token") if isinstance(worker, dict) else None
    if not isinstance(token, str) or not token:
        raise PackageError(f"{label} must contain a non-empty [worker].internal_token")
    admin = document.get("admin")
    if admin is not None:
        if not isinstance(admin, dict):
            raise PackageError(f"{label} [admin] must be a table")
        admin_key = admin.get("key")
        if not isinstance(admin_key, str) or not admin_key.strip():
            raise PackageError(f"{label} [admin].key must be a non-empty string")
        admin_label = admin.get("label", "admin")
        if not isinstance(admin_label, str) or not admin_label.strip():
            raise PackageError(f"{label} [admin].label must be a non-empty string")


def _write_file(path: Path, data: bytes, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    os.chmod(path, mode)


def _build_package(
    output: Path,
    *,
    force: bool,
    secrets_file: Path | None,
) -> None:
    for rel, source in SOURCE_FILES.items():
        _check_regular_source(source, rel)
    if secrets_file is not None:
        _check_regular_source(secrets_file, "--secrets-file")

    existing_secrets: str | None = None
    if output.exists():
        if output.is_symlink() or not output.is_dir():
            raise PackageError(f"output path is not a directory: {output}")
        models_dir = output / "models"
        if models_dir.is_dir() and any(models_dir.iterdir()):
            raise PackageError(
                f"refusing to replace {output}: models/ is not empty; move model snapshots "
                "out of the package output before rebuilding"
            )
        if any(output.iterdir()):
            if not force:
                raise PackageError(
                    f"output directory is not empty: {output}; pass --force to replace it"
                )
            existing_path = output / "config" / "secrets.toml"
            if existing_path.is_file() and not existing_path.is_symlink():
                existing_secrets = existing_path.read_text(encoding="utf-8")
            shutil.rmtree(output)

    stack_toml = SOURCE_FILES["stack.toml"].read_text(encoding="utf-8")
    try:
        tomllib.loads(stack_toml)
    except tomllib.TOMLDecodeError as exc:
        raise PackageError(f"stack.toml is invalid TOML: {exc}") from None

    if secrets_file is not None:
        secrets_text = secrets_file.read_text(encoding="utf-8")
        secrets_label = str(secrets_file)
    elif existing_secrets is not None:
        secrets_text = existing_secrets
        secrets_label = "existing config/secrets.toml"
    else:
        secrets_text = _generated_secrets()
        secrets_label = "generated config/secrets.toml"
    _validate_secrets(secrets_text, secrets_label)

    output.mkdir(parents=True, exist_ok=True)
    (output / "models").mkdir(mode=0o755, exist_ok=True)
    (output / "config").mkdir(mode=0o755, exist_ok=True)
    (output / "templates").mkdir(mode=0o755, exist_ok=True)
    for rel, source in sorted(SOURCE_FILES.items()):
        _write_file(output / rel, source.read_bytes(), 0o644)
    _write_file(output / "config" / "secrets.toml", secrets_text.encode("utf-8"), 0o600)


def _add_tar_entry(tf: tarfile.TarFile, name: str, *, mode: int, data: bytes | None) -> None:
    info = tarfile.TarInfo(name=name)
    info.mtime = 0
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    if data is None:
        info.type = tarfile.DIRTYPE
        info.mode = mode
        info.size = 0
        tf.addfile(info)
    else:
        info.type = tarfile.REGTYPE
        info.mode = mode
        info.size = len(data)
        tf.addfile(info, io.BytesIO(data))


def _iter_archive_entries(output: Path) -> list[tuple[str, int, bytes | None]]:
    entries: list[tuple[str, int, bytes | None]] = [
        (f"{PACKAGE_NAME}/", 0o755, None)
    ]
    for path in sorted(output.rglob("*"), key=lambda p: p.as_posix()):
        rel = f"{PACKAGE_NAME}/{path.relative_to(output).as_posix()}"
        if path.is_dir():
            entries.append((rel + "/", 0o755, None))
        else:
            mode = 0o600 if path.name == "secrets.toml" else 0o644
            entries.append((rel, mode, path.read_bytes()))
    return entries


def _write_archive(output: Path, archive: Path) -> str:
    if archive.suffix not in {".gz", ".tgz", ".tar"}:
        raise PackageError("archive path must end in .tar.gz, .tgz, or .tar")
    archive.parent.mkdir(parents=True, exist_ok=True)
    temporary = archive.with_name(f".{archive.name}.tmp-{os.getpid()}")
    entries = _iter_archive_entries(output)
    try:
        if archive.name.endswith((".tar.gz", ".tgz")):
            with (
                temporary.open("wb") as raw,
                gzip.GzipFile(
                    filename="", mode="wb", fileobj=raw, mtime=0
                ) as compressed,
                tarfile.open(
                    fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT
                ) as tf,
            ):
                for name, mode, data in entries:
                    entry_name = name.rstrip("/") if data is None else name
                    _add_tar_entry(tf, entry_name, mode=mode, data=data)
        else:
            with tarfile.open(temporary, mode="w", format=tarfile.USTAR_FORMAT) as tf:
                for name, mode, data in entries:
                    entry_name = name.rstrip("/") if data is None else name
                    _add_tar_entry(tf, entry_name, mode=mode, data=data)
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)
    return hashlib.sha256(archive.read_bytes()).hexdigest()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the minimal code-only asr-server stack folder from the repository "
            "sources. Existing images and model snapshots are expected on the target."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"output package directory (default: {DEFAULT_OUTPUT.relative_to(ROOT)})",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="optional deterministic archive path (.tar.gz, .tgz, or .tar)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing non-empty output directory; preserves config/secrets.toml",
    )
    parser.add_argument(
        "--secrets-file",
        type=Path,
        default=None,
        help="copy an existing secrets.toml instead of preserving/generating one",
    )
    args = parser.parse_args(argv)
    try:
        output = args.output.expanduser().resolve()
        _build_package(
            output,
            force=args.force,
            secrets_file=args.secrets_file.expanduser().resolve()
            if args.secrets_file is not None
            else None,
        )
        print(f"[PASS] Built minimal code-only stack package: {output}")
        if args.archive is not None:
            archive = args.archive.expanduser().resolve()
            digest = _write_archive(output, archive)
            print(f"[PASS] Archive: {archive}")
            print(f"SHA-256: {digest}")
        return 0
    except PackageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
