"""Offline image bundle assembly, verification, and Docker image export."""

from __future__ import annotations

import argparse
import gzip
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from asr_deploy.common import (
    DeploymentError,
    copy_file,
    format_bytes,
    sha256_file,
)

BUNDLE_FORMAT_VERSION = 1
BUNDLE_NAME = "asr-offline-bundle"
BUNDLE_MANIFEST_NAME = "bundle-manifest.json"
CHECKSUM_MANIFEST_NAME = "SHA256SUMS"
DEFAULT_OUTPUT = Path("dist/asr-offline-bundle")
PYTHON_MINIMUM = "3.12"

PACKAGE_VERSION = "0.1.0"
IMAGE_ARCHIVE_COMPRESSION_LEVEL = 1
IMAGE_EXPORT_PROGRESS_INTERVAL_SECONDS = 5.0


def _print_flush(message: str) -> None:
    print(message, flush=True)


@dataclass(frozen=True)
class ImageSpec:
    """One pinned production image in the offline bundle."""

    key: str
    image: str
    dockerfile: str
    archive_name: str
    description: str


IMAGES: tuple[ImageSpec, ...] = (
    ImageSpec(
        key="gateway",
        image="asr-gateway:0.1.0",
        dockerfile="docker/gateway.Dockerfile",
        archive_name="asr-gateway_0.1.0.tar.gz",
        description="Public API gateway (FastAPI/ONNX Runtime/Silero VAD)",
    ),
    ImageSpec(
        key="supervisor",
        image="asr-supervisor:0.1.0",
        dockerfile="docker/supervisor.Dockerfile",
        archive_name="asr-supervisor_0.1.0.tar.gz",
        description="Private Docker lifecycle supervisor",
    ),
    ImageSpec(
        key="worker-qwen-hf",
        image="asr/worker-qwen-hf:0.1.0",
        dockerfile="docker/worker-qwen-hf.Dockerfile",
        archive_name="asr_worker-qwen-hf_0.1.0.tar.gz",
        description="fihrIA/MoulSot qwen-asr Transformers worker (CUDA 13.x)",
    ),
    ImageSpec(
        key="worker-vllm",
        image="asr/worker-vllm:0.35.0",
        dockerfile="docker/worker-vllm.Dockerfile",
        archive_name="asr_worker-vllm_0.35.0.tar.gz",
        description="Voxtral Mini/Small vLLM worker (v0.35.0, CUDA 13.2)",
    ),
    ImageSpec(
        key="worker-transformers5",
        image="asr/worker-transformers5:0.1.0",
        dockerfile="docker/worker-transformers5.Dockerfile",
        archive_name="asr_worker-transformers5_0.1.0.tar.gz",
        description="Voxtral Realtime/generic Transformers 5 worker (CUDA 13.x)",
    ),
)

CONFIG_EXAMPLES: tuple[str, ...] = (
    "config/gateway.example.toml",
    "config/supervisor.example.toml",
    "config/models.example.toml",
    "config/secrets.example.toml",
)

BUNDLE_SCRIPTS: tuple[str, ...] = (
    "scripts/preflight.py",
    "scripts/load_images.py",
    "scripts/start_stack.py",
    "scripts/stop_stack.py",
    "scripts/status_stack.py",
    "scripts/logs_stack.py",
    "scripts/verify_bundle.py",
    "scripts/verify_docker_stack.py",
    "scripts/smoke_models.py",
    "scripts/load_test.py",
    "scripts/check_worker_qwen_hf.py",
    "scripts/check_worker_vllm.py",
    "scripts/check_worker_transformers5.py",
)

BUNDLE_FIXTURE_FILES: tuple[str, ...] = (
    "fixtures/audio/PROVENANCE.md",
    "fixtures/audio/manifest.json",
    "fixtures/audio/ar.wav",
    "fixtures/audio/en.wav",
    "fixtures/audio/fr.wav",
)
BUNDLED_FIXTURE_AUDIO_FILES = frozenset(
    rel for rel in BUNDLE_FIXTURE_FILES if rel.endswith(".wav")
)

REQUIRED_DOCS: tuple[str, ...] = (
    "README.md",
    "GLOSSARY.md",
    "docs/deployment.md",
    "docs/supervisor.md",
    "docs/worker-contract.md",
    "docs/worker-qwen-hf.md",
    "docs/worker-vllm.md",
    "docs/worker-transformers5.md",
)

BUNDLE_LIBRARY_FILES: tuple[str, ...] = (
    "lib/asr_deploy/__init__.py",
    "lib/asr_deploy/acceptance.py",
    "lib/asr_deploy/bundle.py",
    "lib/asr_deploy/common.py",
    "lib/asr_deploy/fixtures.py",
    "lib/asr_deploy/loadtest.py",
    "lib/asr_deploy/preflight.py",
    "lib/asr_deploy/smoke.py",
    "lib/asr_deploy/stack.py",
    "lib/asr_gateway/__init__.py",
    "lib/asr_gateway/capabilities.py",
    "lib/asr_gateway/languages.py",
    "lib/asr_gateway/manifest.py",
    "lib/asr_gateway/model_discovery.py",
    "lib/asr_gateway/toml_io.py",
)

REQUIRED_BUNDLE_FILES: tuple[str, ...] = (
    "compose.yaml",
    BUNDLE_MANIFEST_NAME,
    CHECKSUM_MANIFEST_NAME,
    *CONFIG_EXAMPLES,
    *BUNDLE_FIXTURE_FILES,
    *BUNDLE_SCRIPTS,
    *REQUIRED_DOCS,
    *BUNDLE_LIBRARY_FILES,
    *(f"images/{spec.archive_name}" for spec in IMAGES),
)

FORBIDDEN_WEIGHT_SUFFIXES = (
    ".safetensors",
    ".gguf",
    ".pt",
    ".pth",
    ".ckpt",
    ".h5",
    ".bin",
    ".onnx",
    ".msgpack",
    ".wav",
    ".mp3",
    ".flac",
)
FORBIDDEN_CONCRETE_CONFIG = frozenset(
    {
        "config/gateway.toml",
        "config/supervisor.toml",
        "config/models.toml",
        "config/secrets.toml",
    }
)
FORBIDDEN_PATH_PARTS = frozenset({"state", "models", "snapshots", "weights"})

_CHECKSUM_LINE = re.compile(r"^([0-9a-f]{64})  (.+)$")


@dataclass(frozen=True)
class BundleResult:
    """Summary returned after assembling a verified offline bundle."""

    output_dir: Path
    manifest: dict[str, Any]
    archive_path: Path | None = None

    @property
    def image_bytes(self) -> int:
        images = self.manifest.get("images", [])
        if not isinstance(images, list):
            return 0
        total = 0
        for entry in images:
            if isinstance(entry, dict) and isinstance(entry.get("bytes"), int):
                total += entry["bytes"]
        return total


ImageProvider = Callable[[ImageSpec, Path], None]
BuilderRunner = Callable[[Sequence[str]], int]


class BundleError(DeploymentError):
    """The offline bundle could not be assembled or verified."""


# -- layout helpers --------------------------------------------------------


def _source_docs(repo_root: Path) -> list[str]:
    docs: list[str] = list(REQUIRED_DOCS)
    docs_dir = repo_root / "docs"
    if docs_dir.is_dir():
        for path in sorted(docs_dir.glob("*.md")):
            rel = path.relative_to(repo_root).as_posix()
            if rel not in docs:
                docs.append(rel)
        adr_dir = docs_dir / "adr"
        if adr_dir.is_dir():
            for path in sorted(adr_dir.glob("*.md")):
                rel = path.relative_to(repo_root).as_posix()
                if rel not in docs:
                    docs.append(rel)
    return docs


def _source_library_files(repo_root: Path) -> list[tuple[Path, str]]:
    """Map repository source modules to bundle lib/ paths."""

    mapping: list[tuple[Path, str]] = []
    deploy_dir = repo_root / "src" / "asr_deploy"
    for path in sorted(deploy_dir.glob("*.py")):
        mapping.append((path, f"lib/asr_deploy/{path.name}"))
    gateway_dir = repo_root / "src" / "asr_gateway"
    for name in (
        "__init__.py",
        "capabilities.py",
        "languages.py",
        "manifest.py",
        "model_discovery.py",
        "toml_io.py",
    ):
        mapping.append((gateway_dir / name, f"lib/asr_gateway/{name}"))
    return mapping


def required_source_files(repo_root: Path) -> list[tuple[Path, str]]:
    """Return every repository file that is copied into the bundle."""

    files: list[tuple[Path, str]] = [
        (repo_root / "compose.prod.yaml", "compose.yaml"),
    ]
    for rel in CONFIG_EXAMPLES:
        files.append((repo_root / rel, rel))
    for rel in BUNDLE_FIXTURE_FILES:
        files.append((repo_root / rel, rel))
    for rel in BUNDLE_SCRIPTS:
        files.append((repo_root / rel, rel))
    for rel in _source_docs(repo_root):
        files.append((repo_root / rel, rel))
    files.extend(_source_library_files(repo_root))
    return files


def validate_source_tree(repo_root: Path) -> None:
    missing: list[str] = []
    for source, destination in required_source_files(repo_root):
        if not source.is_file():
            missing.append(
                f"{source.relative_to(repo_root)} (for bundle {destination})"
            )
    for spec in IMAGES:
        lockfile = repo_root / "docker" / "lockfiles" / f"{spec.key}.txt"
        if not lockfile.is_file():
            missing.append(f"docker/lockfiles/{spec.key}.txt")
    if missing:
        raise BundleError(
            "repository is missing bundle source file(s): " + ", ".join(missing)
        )


def bundle_required_paths() -> list[str]:
    return list(REQUIRED_BUNDLE_FILES)


def forbidden_bundle_path(rel_path: str) -> str | None:
    """Return a reason when a relative bundle path is forbidden (weights/secrets/state)."""

    rel = rel_path.replace("\\", "/")
    parts = [part for part in rel.split("/") if part]
    if any(part in FORBIDDEN_PATH_PARTS for part in parts):
        return "state/model/weights directory is not allowed in the bundle"
    if rel in FORBIDDEN_CONCRETE_CONFIG:
        return "concrete configuration or secrets file is not allowed in the bundle"
    name = parts[-1].lower() if parts else ""
    if name == "secrets.toml" or name == ".env" or name.startswith(".env."):
        return "secrets/environment file is not allowed in the bundle"
    if (
        any(name.endswith(suffix) for suffix in FORBIDDEN_WEIGHT_SUFFIXES)
        and rel not in BUNDLED_FIXTURE_AUDIO_FILES
    ):
        return "weight/audio/state artifact is not allowed in the bundle"
    if name.endswith((".sqlite", ".sqlite3", ".db")):
        return "runtime state database is not allowed in the bundle"
    return None


def _safe_relative(rel_path: str) -> Path:
    candidate = Path(rel_path)
    if candidate.is_absolute() or ".." in candidate.parts or not rel_path:
        raise BundleError(f"unsafe relative path in bundle metadata: {rel_path!r}")
    return candidate


def _iter_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise BundleError(f"bundle must not contain symlinks: {path}")
        if path.is_file():
            files.append(path)
        elif path.is_dir():
            continue
        else:
            raise BundleError(f"bundle contains unsupported non-regular entry: {path}")
    return files


def _check_compose_file(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise BundleError("bundle compose.yaml is empty")
    if re.search(r"(?m)^\s*build\s*:", text):
        raise BundleError("bundle compose.yaml must not contain build directives")
    for tag in ("asr-gateway:0.1.0", "asr-supervisor:0.1.0"):
        if tag not in text:
            raise BundleError(f"bundle compose.yaml is missing image {tag}")
    if "127.0.0.1:9090:9090" not in text or "8080:8080" not in text:
        raise BundleError(
            "bundle compose.yaml is missing expected gateway port mappings"
        )
    if "pull_policy: never" not in text:
        raise BundleError(
            "bundle compose.yaml must set pull_policy: never for offline use"
        )


# -- image build and export ------------------------------------------------


def docker_build_commands(repo_root: Path) -> list[list[str]]:
    return [
        [
            "docker",
            "build",
            "--file",
            spec.dockerfile,
            "--tag",
            spec.image,
            str(repo_root),
        ]
        for spec in IMAGES
    ]


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, remainder = divmod(total, 60)
    if minutes:
        return f"{minutes}m{remainder:02d}s"
    return f"{remainder}s"


def export_image_archive(
    spec: ImageSpec,
    destination: Path,
    *,
    repo_root: Path,
    printer: Callable[[str], None] | None = None,
    progress_interval_seconds: float = IMAGE_EXPORT_PROGRESS_INTERVAL_SECONDS,
) -> None:
    """Stream ``docker save`` through fast gzip into the destination archive."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=destination.name + ".", suffix=".tmp", dir=str(destination.parent)
    )
    temporary = Path(temporary_name)
    started = time.monotonic()
    if printer is not None:
        printer(f"Exporting {spec.image} to {destination} ...")
    try:
        with temporary.open("wb") as raw_handle:
            try:
                process = subprocess.Popen(
                    ["docker", "save", spec.image],
                    cwd=str(repo_root),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
            except FileNotFoundError:
                raise BundleError("docker is not installed or not on PATH") from None
            if process.stdout is None or process.stderr is None:
                raise BundleError("failed to capture docker save output")
            uncompressed_bytes = 0
            last_progress = started
            with gzip.GzipFile(
                fileobj=raw_handle,
                mode="wb",
                compresslevel=IMAGE_ARCHIVE_COMPRESSION_LEVEL,
                mtime=0,
            ) as compressed:
                while True:
                    chunk = process.stdout.read(1024 * 1024)
                    if not chunk:
                        break
                    uncompressed_bytes += len(chunk)
                    compressed.write(chunk)
                    now = time.monotonic()
                    if (
                        printer is not None
                        and now - last_progress >= progress_interval_seconds
                    ):
                        printer(
                            f"  {spec.image}: {format_bytes(uncompressed_bytes)} read, "
                            f"{format_bytes(temporary.stat().st_size)} compressed "
                            f"({_format_elapsed(now - started)} elapsed)"
                        )
                        last_progress = now
            stderr_bytes = process.stderr.read()
            returncode = process.wait()
        if returncode != 0:
            detail = stderr_bytes.decode("utf-8", errors="replace").strip()
            if len(detail) > 800:
                detail = detail[:800] + "..."
            raise BundleError(
                f"docker save failed for {spec.image} (exit {returncode}): {detail}"
            )
        if uncompressed_bytes == 0 or temporary.stat().st_size == 0:
            raise BundleError(f"docker save produced an empty archive for {spec.image}")
        temporary.replace(destination)
        if printer is not None:
            printer(
                f"Exported {spec.image}: {format_bytes(uncompressed_bytes)} read, "
                f"{format_bytes(destination.stat().st_size)} compressed in "
                f"{_format_elapsed(time.monotonic() - started)}"
            )
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def build_images(
    repo_root: Path,
    *,
    runner: BuilderRunner | None = None,
    printer: Callable[[str], None] = print,
) -> None:
    """Build all pinned production images in dependency-safe order."""

    run = runner or _run_build_command
    for spec, command in zip(IMAGES, docker_build_commands(repo_root), strict=True):
        printer(f"Building {spec.image} from {spec.dockerfile} ...")
        returncode = run(command)
        if returncode != 0:
            raise BundleError(
                f"docker build failed for {spec.image} (exit {returncode}); "
                f"inspect `{' '.join(command)}` output and retry"
            )
    printer(f"Built {len(IMAGES)} production images.")


def _run_build_command(command: Sequence[str]) -> int:
    try:
        completed = subprocess.run(list(command), check=False)
    except FileNotFoundError:
        raise BundleError("docker is not installed or not on PATH") from None
    return completed.returncode


# -- assembly / manifest / verification -----------------------------------


def _write_manifest_and_checksums(
    output_dir: Path,
    *,
    version: str,
    build_metadata: dict[str, Any] | None,
) -> dict[str, Any]:
    file_paths = _iter_files(output_dir)
    files_meta: list[dict[str, Any]] = []
    images_meta: list[dict[str, Any]] = []
    by_rel = {path.relative_to(output_dir).as_posix(): path for path in file_paths}
    for rel in sorted(by_rel):
        path = by_rel[rel]
        entry = {
            "path": rel,
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }
        files_meta.append(entry)
        matching = [spec for spec in IMAGES if f"images/{spec.archive_name}" == rel]
        if matching:
            spec = matching[0]
            images_meta.append(
                {
                    "key": spec.key,
                    "image": spec.image,
                    "file": rel,
                    "sha256": entry["sha256"],
                    "bytes": entry["bytes"],
                }
            )
    if len(images_meta) != len(IMAGES):
        raise BundleError("bundle image archives are incomplete")

    manifest: dict[str, Any] = {
        "format_version": BUNDLE_FORMAT_VERSION,
        "name": BUNDLE_NAME,
        "version": version,
        "created_at": datetime.now(UTC).replace(microsecond=0).isoformat(),
        "python_minimum": PYTHON_MINIMUM,
        "compose": "compose.yaml",
        "checksum_manifest": CHECKSUM_MANIFEST_NAME,
        "images": images_meta,
        "config_examples": list(CONFIG_EXAMPLES),
        "files": files_meta,
    }
    if build_metadata:
        manifest["build_metadata"] = build_metadata
    manifest_path = output_dir / BUNDLE_MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    all_files = _iter_files(output_dir)
    lines: list[str] = []
    for path in sorted(
        all_files, key=lambda item: item.relative_to(output_dir).as_posix()
    ):
        rel = path.relative_to(output_dir).as_posix()
        lines.append(f"{sha256_file(path)}  {rel}")
    (output_dir / CHECKSUM_MANIFEST_NAME).write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return manifest


def _default_image_provider(
    repo_root: Path, printer: Callable[[str], None] | None = None
) -> ImageProvider:
    def provider(spec: ImageSpec, destination: Path) -> None:
        export_image_archive(spec, destination, repo_root=repo_root, printer=printer)

    return provider


def _gzip_archive_problem(path: Path, *, image: str, display: str) -> str | None:
    with path.open("rb") as handle:
        if handle.read(2) != b"\x1f\x8b":
            return f"image archive is not gzip-compressed: {display}"
    if path.stat().st_size == 0:
        return f"image archive is empty for {image}"
    return None


def assemble_bundle(
    repo_root: Path,
    output_dir: Path,
    *,
    version: str = PACKAGE_VERSION,
    image_provider: ImageProvider | None = None,
    force: bool = False,
    build_metadata: dict[str, Any] | None = None,
    printer: Callable[[str], None] | None = None,
) -> BundleResult:
    """Assemble and verify an offline bundle directory.

    ``image_provider`` is injectable so tests can assemble a complete bundle
    without Docker. By default it runs ``docker save`` for each pinned image.
    """

    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    validate_source_tree(repo_root)
    if output_dir.exists():
        if not output_dir.is_dir():
            raise BundleError(
                f"output path exists and is not a directory: {output_dir}"
            )
        if any(output_dir.iterdir()):
            if not force:
                raise BundleError(
                    f"output directory is not empty: {output_dir}; use --force to replace it"
                )
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    created_output = True
    try:
        for source, rel_destination in required_source_files(repo_root):
            if rel_destination == "compose.yaml":
                copy_file(source, output_dir / rel_destination, mode=0o644)
            elif rel_destination.startswith("scripts/"):
                copy_file(source, output_dir / rel_destination, mode=0o755)
            else:
                copy_file(source, output_dir / rel_destination, mode=0o644)

        provider = image_provider or _default_image_provider(repo_root, printer)
        images_dir = output_dir / "images"
        images_dir.mkdir(parents=True, exist_ok=True)
        for spec in IMAGES:
            archive_path = images_dir / spec.archive_name
            provider(spec, archive_path)
            if not archive_path.is_file():
                raise BundleError(
                    f"image provider did not create archive for {spec.image}: {archive_path}"
                )
            problem = _gzip_archive_problem(
                archive_path, image=spec.image, display=str(archive_path)
            )
            if problem is not None:
                raise BundleError(problem)

        manifest = _write_manifest_and_checksums(
            output_dir, version=version, build_metadata=build_metadata
        )
        verify_bundle(output_dir)
        created_output = False
        return BundleResult(output_dir=output_dir, manifest=manifest)
    finally:
        if created_output and output_dir.exists():
            # Do not leave a partially assembled bundle behind on failure.
            shutil.rmtree(output_dir, ignore_errors=True)


def verify_bundle(
    bundle_dir: Path, *, allow_operator_configs: bool = False
) -> dict[str, Any]:
    """Verify bundle layout, checksums, image metadata, and exclusion rules.

    With ``allow_operator_configs=True``, target-created concrete configuration
    files under ``config/`` (gateway/supervisor/models/secrets) are treated as
    operator overlays and ignored; all pristine bundle files are still verified.
    """

    bundle_dir = bundle_dir.resolve()
    if not bundle_dir.is_dir():
        raise BundleError(f"bundle directory does not exist: {bundle_dir}")
    manifest_path = bundle_dir / BUNDLE_MANIFEST_NAME
    checksums_path = bundle_dir / CHECKSUM_MANIFEST_NAME
    errors: list[str] = []

    for required in REQUIRED_BUNDLE_FILES:
        if required in (BUNDLE_MANIFEST_NAME, CHECKSUM_MANIFEST_NAME):
            continue
        if not (bundle_dir / required).is_file():
            errors.append(f"missing required file: {required}")
    if not manifest_path.is_file():
        errors.append(f"missing {BUNDLE_MANIFEST_NAME}")
    if not checksums_path.is_file():
        errors.append(f"missing {CHECKSUM_MANIFEST_NAME}")
    if errors:
        raise BundleError("; ".join(errors))

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise BundleError(f"cannot parse {BUNDLE_MANIFEST_NAME}: {exc}") from None
    if not isinstance(manifest, dict):
        raise BundleError(f"{BUNDLE_MANIFEST_NAME} root must be a JSON object")
    if manifest.get("format_version") != BUNDLE_FORMAT_VERSION:
        raise BundleError(
            f"unsupported bundle format version {manifest.get('format_version')!r}; "
            f"expected {BUNDLE_FORMAT_VERSION}"
        )

    all_files = _iter_files(bundle_dir)
    rel_files = {path.relative_to(bundle_dir).as_posix(): path for path in all_files}
    operator_configs = (
        {rel for rel in rel_files if rel in FORBIDDEN_CONCRETE_CONFIG}
        if allow_operator_configs
        else set()
    )
    for rel in sorted(rel_files):
        if rel in operator_configs:
            continue
        reason = forbidden_bundle_path(rel)
        if reason is not None:
            errors.append(f"{rel}: {reason}")

    listed: dict[str, str] = {}
    try:
        checksum_lines = checksums_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise BundleError(f"cannot read {CHECKSUM_MANIFEST_NAME}: {exc}") from None
    for line_number, line in enumerate(checksum_lines, start=1):
        if not line.strip():
            continue
        match = _CHECKSUM_LINE.fullmatch(line)
        if match is None:
            errors.append(f"malformed {CHECKSUM_MANIFEST_NAME} line {line_number}")
            continue
        digest, rel = match.group(1), match.group(2)
        try:
            _safe_relative(rel)
        except BundleError as exc:
            errors.append(str(exc))
            continue
        if rel in operator_configs:
            errors.append(
                f"operator configuration {rel} must not be listed in {CHECKSUM_MANIFEST_NAME}"
            )
            continue
        if rel in listed:
            errors.append(f"duplicate checksum entry for {rel}")
            continue
        listed[rel] = digest
        path = rel_files.get(rel)
        if path is None:
            errors.append(f"checksummed file is missing: {rel}")
            continue
        reason = forbidden_bundle_path(rel)
        if reason is not None:
            errors.append(f"{rel}: {reason}")
        actual = sha256_file(path)
        if actual != digest:
            errors.append(f"checksum mismatch for {rel}")
    expected_listed = set(rel_files) - {CHECKSUM_MANIFEST_NAME} - operator_configs
    unlisted = sorted(expected_listed - set(listed))
    if unlisted:
        errors.append("files not listed in SHA256SUMS: " + ", ".join(unlisted))

    images = manifest.get("images")
    if not isinstance(images, list) or len(images) != len(IMAGES):
        errors.append("bundle manifest images list is incomplete")
    else:
        seen_keys: set[str] = set()
        for entry in images:
            if not isinstance(entry, dict):
                errors.append("bundle manifest image entry is malformed")
                continue
            key = entry.get("key")
            image_value = entry.get("image")
            archive_rel = entry.get("file")
            archive_digest = entry.get("sha256")
            size = entry.get("bytes")
            if (
                not isinstance(key, str)
                or not isinstance(image_value, str)
                or not isinstance(archive_rel, str)
            ):
                errors.append("bundle manifest image entry has invalid fields")
                continue
            seen_keys.add(key)
            spec_match = next((spec for spec in IMAGES if spec.key == key), None)
            if spec_match is None:
                errors.append(f"unknown bundle image key: {key}")
                continue
            if image_value != spec_match.image:
                errors.append(f"bundle image tag mismatch for {key}: {image_value}")
            expected_rel = f"images/{spec_match.archive_name}"
            if archive_rel != expected_rel:
                errors.append(
                    f"bundle image archive path mismatch for {key}: {archive_rel}"
                )
            path = rel_files.get(archive_rel)
            if path is None:
                errors.append(f"bundle image archive is missing: {archive_rel}")
                continue
            if archive_digest != sha256_file(path):
                errors.append(f"bundle manifest checksum mismatch for {archive_rel}")
            if not isinstance(size, int) or size != path.stat().st_size:
                errors.append(f"bundle manifest size mismatch for {archive_rel}")
        if seen_keys != {spec.key for spec in IMAGES}:
            errors.append("bundle manifest does not cover every pinned image")
        for spec in IMAGES:
            archive = bundle_dir / "images" / spec.archive_name
            if archive.is_file():
                problem = _gzip_archive_problem(
                    archive,
                    image=spec.image,
                    display=f"images/{spec.archive_name}",
                )
                if problem is not None:
                    errors.append(problem)

    files_meta = manifest.get("files")
    if not isinstance(files_meta, list):
        errors.append("bundle manifest files list is missing")
    else:
        manifest_paths: set[str] = set()
        for entry in files_meta:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                errors.append("bundle manifest file entry is malformed")
                continue
            rel = entry["path"]
            manifest_paths.add(rel)
            path = rel_files.get(rel)
            if path is None:
                errors.append(f"bundle manifest references missing file: {rel}")
                continue
            if entry.get("sha256") != sha256_file(path):
                errors.append(f"bundle manifest file checksum mismatch: {rel}")
        expected_files = (
            set(rel_files)
            - {BUNDLE_MANIFEST_NAME, CHECKSUM_MANIFEST_NAME}
            - operator_configs
        )
        missing_from_manifest = sorted(expected_files - manifest_paths)
        if missing_from_manifest:
            errors.append(
                "files missing from bundle manifest: "
                + ", ".join(missing_from_manifest)
            )

    compose_path = bundle_dir / "compose.yaml"
    if compose_path.is_file():
        try:
            _check_compose_file(compose_path)
        except BundleError as exc:
            errors.append(str(exc))

    if errors:
        raise BundleError("bundle verification failed: " + "; ".join(errors))
    return manifest


def create_bundle_archive(
    bundle_dir: Path,
    archive_path: Path,
    *,
    printer: Callable[[str], None] | None = None,
) -> None:
    """Pack a verified bundle directory into a tar or tar.gz archive."""

    bundle_dir = bundle_dir.resolve()
    archive_path = archive_path.resolve()
    verify_bundle(bundle_dir)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    filename = archive_path.name.lower()
    if filename.endswith(".tar.gz") or filename.endswith(".tgz"):
        mode: Literal["w:gz", "w"] = "w:gz"
    elif filename.endswith(".tar"):
        mode = "w"
    else:
        raise BundleError(
            f"unsupported archive extension for {archive_path}; use .tar, .tar.gz, or .tgz"
        )
    if printer is not None:
        printer(f"Packing bundle archive {archive_path} ...")

    def add_members(archive: tarfile.TarFile) -> None:
        for path in sorted(bundle_dir.rglob("*")):
            rel = path.relative_to(bundle_dir).as_posix()
            arcname = f"{bundle_dir.name}/{rel}"
            archive.add(path, arcname=arcname, recursive=False)

    if mode == "w:gz":
        with tarfile.open(
            archive_path, "w:gz", compresslevel=IMAGE_ARCHIVE_COMPRESSION_LEVEL
        ) as archive:
            add_members(archive)
    else:
        with tarfile.open(archive_path, "w") as archive:
            add_members(archive)
    if printer is not None:
        printer(
            f"Bundle archive created: {archive_path} ({format_bytes(archive_path.stat().st_size)})"
        )


def verify_bundle_archive(archive_path: Path) -> list[str]:
    """Validate archive member safety and required top-level entries."""

    archive_path = archive_path.resolve()
    if not archive_path.is_file():
        raise BundleError(f"bundle archive does not exist: {archive_path}")
    try:
        with tarfile.open(archive_path, "r:*") as archive:
            members = archive.getmembers()
    except (OSError, tarfile.TarError) as exc:
        raise BundleError(f"cannot read bundle archive {archive_path}: {exc}") from None
    names = [member.name for member in members]
    errors: list[str] = []
    if not members:
        raise BundleError("bundle archive is empty")
    for member in members:
        if not (member.isdir() or member.isfile()):
            errors.append(f"unsafe archive member type: {member.name}")
        candidate = Path(member.name)
        if (
            not member.name
            or candidate.is_absolute()
            or ".." in candidate.parts
            or "\\" in member.name
        ):
            errors.append(f"unsafe archive member: {member.name}")
    top_levels = {Path(member.name).parts[0] for member in members if member.name}
    if len(top_levels) != 1:
        errors.append("bundle archive must contain exactly one top-level directory")
    roots = [Path(member.name) for member in members]
    for required in ("compose.yaml", CHECKSUM_MANIFEST_NAME, BUNDLE_MANIFEST_NAME):
        if not any(
            len(root.parts) == 2 and root.parts[-1] == required for root in roots
        ):
            errors.append(f"bundle archive is missing {required}")
    if errors:
        raise BundleError("bundle archive verification failed: " + "; ".join(errors))
    return names


# -- CLI -------------------------------------------------------------------


def _read_project_version(repo_root: Path) -> str:
    pyproject = repo_root / "pyproject.toml"
    try:
        text = pyproject.read_text(encoding="utf-8")
    except OSError:
        return PACKAGE_VERSION
    match = re.search(r'(?m)^version\s*=\s*"([^"]+)"', text)
    return match.group(1) if match else PACKAGE_VERSION


def build_offline_bundle_main(
    argv: Sequence[str] | None = None,
    *,
    repo_root: Path,
    printer: Callable[[str], None] = _print_flush,
) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build the five pinned production images and assemble a verified offline "
            "bundle with compressed image tarballs, Compose configuration, example "
            "configs, scripts, docs, and SHA-256 checksums. Model weights, real "
            "secrets, and runtime state are never included."
        )
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"bundle output directory (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="bundle version label (defaults to the project version)",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="also pack the verified bundle directory into a .tar.gz/.tar archive",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing non-empty output directory",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate sources and print build/layout plan without Docker or writes",
    )
    args = parser.parse_args(argv)
    version = args.version or _read_project_version(repo_root)
    output = args.output if args.output.is_absolute() else Path.cwd() / args.output
    archive = (
        None
        if args.archive is None
        else (args.archive if args.archive.is_absolute() else Path.cwd() / args.archive)
    )
    try:
        validate_source_tree(repo_root)
        if args.dry_run:
            printer(f"Repo root: {repo_root}")
            printer(f"Bundle output: {output} (version {version})")
            printer("Docker build commands:")
            for command in docker_build_commands(repo_root):
                printer("  " + " ".join(command))
            printer("Image exports (docker save | gzip):")
            for spec in IMAGES:
                printer(f"  {spec.image} -> images/{spec.archive_name}")
            files = required_source_files(repo_root)
            printer(f"Files copied: {len(files)} (+ {len(IMAGES)} image archives)")
            printer("Bundle layout:")
            for directory in ("config", "docs", "images", "lib", "scripts"):
                printer(f"  {directory}/")
            for name in ("compose.yaml", BUNDLE_MANIFEST_NAME, CHECKSUM_MANIFEST_NAME):
                printer(f"  {name}")
            if archive is not None:
                printer(f"Bundle archive: {archive}")
            printer("Dry run complete; nothing was built or written.")
            return 0

        build_images(repo_root, printer=printer)
        result = assemble_bundle(
            repo_root,
            output,
            version=version,
            force=args.force,
            build_metadata={
                "source_repository": "asr-server",
                "image_count": len(IMAGES),
            },
            printer=printer,
        )
        if archive is not None:
            create_bundle_archive(result.output_dir, archive, printer=printer)
            verify_bundle_archive(archive)
        printer(f"Offline bundle assembled at {result.output_dir}")
        printer(
            f"Images: {len(IMAGES)} ({format_bytes(result.image_bytes)} compressed)"
        )
        printer(f"Checksums: {result.output_dir / CHECKSUM_MANIFEST_NAME}")
        if archive is not None:
            printer(f"Archive: {archive} ({format_bytes(archive.stat().st_size)})")
        return 0
    except DeploymentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


def verify_bundle_main(
    argv: Sequence[str] | None = None,
    *,
    default_bundle_dir: Path,
    printer: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the offline bundle layout, SHA256SUMS, bundle manifest, image "
            "archives, and absence of weights, secrets, or runtime state."
        )
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=default_bundle_dir,
        help=f"bundle root directory (default: {default_bundle_dir})",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        default=None,
        help="also verify a .tar/.tar.gz bundle archive's member layout",
    )
    parser.add_argument(
        "--allow-operator-configs",
        action="store_true",
        help=(
            "ignore target-created config/{gateway,supervisor,models,secrets}.toml "
            "overlays when verifying an extracted bundle"
        ),
    )
    args = parser.parse_args(argv)
    try:
        manifest = verify_bundle(
            args.bundle_dir,
            allow_operator_configs=args.allow_operator_configs,
        )
        images = manifest.get("images", [])
        count = len(images) if isinstance(images, list) else 0
        if args.archive is not None:
            members = verify_bundle_archive(args.archive)
            printer(f"Archive OK: {args.archive} ({len(members)} entries)")
        printer(
            f"Bundle OK: {args.bundle_dir} (version {manifest.get('version')}, "
            f"{count} images, checksums and exclusions verified)"
        )
        return 0
    except DeploymentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
