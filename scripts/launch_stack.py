#!/usr/bin/env python3
"""Verify and launch the self-contained offline ASR stack.

This script lives at the root of the transferable stack directory, next to
``bundle/``, ``models/``, ``templates/``, and ``state/``. It verifies the
bundle checksums and model snapshots, renders the runtime configs with the
actual stack root path, prepares permissions, runs preflight, loads whichever
pinned images are needed by the enabled models, starts the Compose stack, and
waits for readiness.

Everything stays inside the stack directory: no host paths such as ``/models``
or ``/var/lib/asr`` are required.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import stat
import subprocess
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path, PurePosixPath
from typing import Any

if sys.version_info < (3, 12):  # noqa: UP036 - host may run an older Python
    sys.exit(
        f"error: {Path(__file__).name} requires Python 3.12+; "
        f"found {sys.version_info.major}.{sys.version_info.minor}"
    )


sys.dont_write_bytecode = True  # keep the stack directory free of __pycache__

PLACEHOLDER = "@STACK_ROOT@"
STATE_UID = 10001
STATE_GID = 10001
REQUIRED_MODEL_IDS = (
    "fihria-asr-1.7b",
    "moulsot-0.3",
    "voxtral-realtime-4b",
    "voxtral-realtime-4b-arabic",
)
REQUIRED_MODEL_FILES: dict[str, tuple[str, ...]] = {
    "fihria-asr-1.7b": (
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "chat_template.json",
        "model.safetensors",
    ),
    "moulsot-0.3": (
        "config.json",
        "generation_config.json",
        "preprocessor_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "special_tokens_map.json",
        "chat_template.json",
        "added_tokens.json",
        "model.safetensors",
    ),
    "voxtral-realtime-4b": (
        "config.json",
        "params.json",
        "tekken.json",
        "model.safetensors",
    ),
    "voxtral-realtime-4b-arabic": (
        "config.json",
        "params.json",
        "tekken.json",
        "model.safetensors",
    ),
}
TEMPLATE_FILES = {
    "gateway.toml": "gateway.toml",
    "supervisor.toml": "supervisor.toml",
    "models.toml": "models.toml",
    "secrets.toml": "secrets.toml",
    "compose.runtime.yaml": "compose.runtime.yaml",
}
STACK_IMAGES = ("asr-gateway:0.1.0", "asr-supervisor:0.1.0")


class LaunchError(Exception):
    """A packaging, verification, or launch step failed."""


def _real_root(value: Path) -> Path:
    candidate = value.expanduser()
    if candidate.is_symlink():
        raise LaunchError(f"stack root must not be a symlink: {candidate}")
    candidate = candidate.resolve()
    if not candidate.is_dir():
        raise LaunchError(f"stack root does not exist or is not a directory: {candidate}")
    return candidate


def _add_bundle_library(bundle_dir: Path) -> None:
    lib = bundle_dir / "lib"
    if not (lib / "asr_deploy").is_dir():
        raise LaunchError(
            f"bundle library directory is missing: {lib}; restore the offline bundle"
        )
    sys.path.insert(0, str(lib))


def _check_regular_file(path: Path, label: str) -> None:
    if path.is_symlink():
        raise LaunchError(f"{label} must not be a symlink: {path}")
    if not path.is_file():
        raise LaunchError(f"missing required {label}: {path}")


def _reject_symlinks(root: Path, label: str) -> None:
    if root.is_symlink():
        raise LaunchError(f"{label} must not be a symlink: {root}")
    if not root.is_dir():
        raise LaunchError(f"{label} directory is missing: {root}")
    for current, dirs, files in os.walk(root, followlinks=False):
        for name in [*dirs, *files]:
            entry = Path(current) / name
            if entry.is_symlink():
                raise LaunchError(f"{label} contains a symlink: {entry}")


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(8 * 1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _format_bytes(size: int) -> str:
    value = float(size)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if value < 1024.0 or unit == "TiB":
            return f"{value:.2f} {unit}" if unit != "B" else f"{int(value)} B"
        value /= 1024.0
    return f"{size} B"


def _safe_relative(value: Any, label: str) -> PurePosixPath:
    if not isinstance(value, str) or not value or "\\" in value:
        raise LaunchError(f"invalid {label} path in snapshot manifest: {value!r}")
    candidate = PurePosixPath(value)
    if candidate.is_absolute() or ".." in candidate.parts or "." in candidate.parts:
        raise LaunchError(f"unsafe {label} path in snapshot manifest: {value!r}")
    return candidate


def _verify_model_snapshots(
    root: Path,
    *,
    verify_hashes: bool,
    printer: Any,
) -> dict[str, Any]:
    models_dir = root / "models"
    _reject_symlinks(models_dir, "Model directory")
    manifest_path = models_dir / "snapshot-manifest.json"
    _check_regular_file(manifest_path, "snapshot manifest")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise LaunchError(f"cannot parse {manifest_path}: {exc}") from None
    if not isinstance(manifest, dict) or manifest.get("format_version") != 1:
        raise LaunchError(f"unsupported or malformed snapshot manifest: {manifest_path}")
    entries = manifest.get("models")
    if not isinstance(entries, dict):
        raise LaunchError(f"snapshot manifest is missing models mapping: {manifest_path}")

    expected = set(REQUIRED_MODEL_IDS)
    actual = set(entries)
    missing_models = sorted(expected - actual)
    unexpected_models = sorted(actual - expected)
    if missing_models:
        raise LaunchError(
            "snapshot manifest is missing model(s): " + ", ".join(missing_models)
        )
    if unexpected_models:
        raise LaunchError(
            "snapshot manifest declares unexpected model(s): "
            + ", ".join(unexpected_models)
        )

    total_bytes = 0
    for model_id in REQUIRED_MODEL_IDS:
        entry = entries[model_id]
        if not isinstance(entry, dict):
            raise LaunchError(f"snapshot manifest entry for {model_id} is malformed")
        model_dir = models_dir / model_id
        if model_dir.is_symlink() or not model_dir.is_dir():
            raise LaunchError(f"model snapshot directory is missing: {model_dir}")
        files = entry.get("files")
        if not isinstance(files, dict):
            raise LaunchError(f"snapshot manifest for {model_id} has no files mapping")
        required = REQUIRED_MODEL_FILES[model_id]
        missing: list[str] = []
        model_bytes = 0
        seen_files = 0
        for name in required:
            target = model_dir / name
            if target.is_symlink() or not target.is_file():
                missing.append(name)
        for raw_rel, metadata in files.items():
            rel = _safe_relative(raw_rel, f"{model_id} snapshot")
            if not isinstance(metadata, dict):
                raise LaunchError(
                    f"snapshot manifest metadata for {model_id}/{rel} is malformed"
                )
            expected_size = metadata.get("bytes")
            expected_digest = metadata.get("sha256")
            if not isinstance(expected_size, int) or isinstance(expected_size, bool):
                raise LaunchError(
                    f"snapshot manifest size for {model_id}/{rel} is malformed"
                )
            if verify_hashes and (
                not isinstance(expected_digest, str)
                or len(expected_digest) != 64
                or any(ch not in "0123456789abcdef" for ch in expected_digest)
            ):
                raise LaunchError(
                    f"snapshot manifest sha256 for {model_id}/{rel} is malformed"
                )
            target = model_dir.joinpath(*rel.parts)
            if target.is_symlink() or not target.is_file():
                missing.append(str(rel))
                continue
            actual_size = target.stat().st_size
            if actual_size != expected_size:
                raise LaunchError(
                    f"size mismatch for {model_id}/{rel}: expected {expected_size} bytes, "
                    f"found {actual_size}"
                )
            if verify_hashes:
                actual_digest = _sha256_file(target)
                if actual_digest != expected_digest:
                    raise LaunchError(
                        f"SHA-256 mismatch for {model_id}/{rel}: expected "
                        f"{expected_digest}, found {actual_digest}"
                    )
            model_bytes += actual_size
            seen_files += 1
        if missing:
            raise LaunchError(
                f"model snapshot {model_id} is missing required file(s): "
                + ", ".join(sorted(set(missing)))
            )
        if seen_files == 0:
            raise LaunchError(f"snapshot manifest for {model_id} lists no files")
        total_bytes += model_bytes
        printer(
            f"[PASS] Model {model_id}: {seen_files} files, "
            f"{_format_bytes(model_bytes)} "
            f"({entry.get('repo')} @ {str(entry.get('revision'))[:12]})"
        )
    printer(
        f"[PASS] Model snapshots: {len(REQUIRED_MODEL_IDS)} models, "
        f"{_format_bytes(total_bytes)} verified"
        + (" (including SHA-256)" if verify_hashes else "")
    )
    return manifest


def _render_text(template: Path, root: Path, label: str) -> str:
    _check_regular_file(template, label)
    text = template.read_text(encoding="utf-8")
    rendered = text.replace(PLACEHOLDER, str(root))
    if PLACEHOLDER in rendered:
        raise LaunchError(f"unexpanded placeholder remains in {template}")
    return rendered


def _write_atomic(path: Path, text: str, mode: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        temporary.write_text(text, encoding="utf-8")
        os.chmod(temporary, mode)
        os.replace(temporary, path)
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink(missing_ok=True)


def _verify_template_contents(root: Path, bundle_dir: Path) -> dict[str, str]:
    templates_dir = root / "templates"
    _reject_symlinks(templates_dir, "Template directory")
    rendered: dict[str, str] = {}
    for source_name, destination_name in TEMPLATE_FILES.items():
        template = templates_dir / source_name
        rendered[destination_name] = _render_text(
            template, root, f"template {source_name}"
        )

    config_names = ("gateway.toml", "supervisor.toml", "models.toml", "secrets.toml")
    for name in config_names:
        try:
            tomllib.loads(rendered[name])
        except tomllib.TOMLDecodeError as exc:
            raise LaunchError(f"rendered template {name} is invalid TOML: {exc}") from None

    compose_text = rendered["compose.runtime.yaml"]
    for expected in (
        "asr-supervisor:0.1.0",
        "asr-gateway:0.1.0",
        "pull_policy: never",
        f"{root / 'models'}:{root / 'models'}:ro",
        f"{root / 'state'}:{root / 'state'}",
    ):
        if expected not in compose_text:
            raise LaunchError(
                f"compose.runtime.yaml template is missing expected content: {expected}"
            )

    _check_regular_file(bundle_dir / "compose.yaml", "bundle Compose file")
    return rendered


def _render_runtime_files(
    root: Path,
    bundle_dir: Path,
    rendered: dict[str, str],
    *,
    printer: Any,
) -> None:
    config_dir = bundle_dir / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    for name in ("gateway.toml", "supervisor.toml", "models.toml", "secrets.toml"):
        destination = config_dir / name
        mode = 0o600 if name == "secrets.toml" else 0o644
        _write_atomic(destination, rendered[name], mode)
    _write_atomic(root / "compose.runtime.yaml", rendered["compose.runtime.yaml"], 0o644)
    printer(f"[PASS] Rendered runtime configs under {root}")


def _ensure_model_permissions(root: Path) -> None:
    models_dir = root / "models"
    for current, dirs, files in os.walk(models_dir, followlinks=False):
        for name in dirs:
            path = Path(current) / name
            if not path.is_symlink():
                current_mode = stat.S_IMODE(path.stat().st_mode)
                os.chmod(path, current_mode | 0o055)
        for name in files:
            path = Path(current) / name
            if not path.is_symlink():
                current_mode = stat.S_IMODE(path.stat().st_mode)
                os.chmod(path, current_mode | 0o044)


def _prepare_runtime_permissions(root: Path, bundle_dir: Path, *, printer: Any) -> None:
    if os.geteuid() != 0:
        raise LaunchError(
            "launching requires root so the state directory and secrets file can be "
            f"owned by UID {STATE_UID}; run: sudo python3 {Path(__file__).resolve()}"
        )

    _ensure_model_permissions(root)
    state_dir = root / "state"
    if state_dir.is_symlink():
        raise LaunchError(f"state directory must not be a symlink: {state_dir}")
    state_dir.mkdir(parents=True, exist_ok=True)
    os.chown(state_dir, STATE_UID, STATE_GID)
    os.chmod(state_dir, 0o750)

    secrets_path = bundle_dir / "config" / "secrets.toml"
    os.chown(secrets_path, STATE_UID, STATE_GID)
    os.chmod(secrets_path, 0o600)
    printer(
        f"[PASS] Runtime permissions: {state_dir} ({STATE_UID}:{STATE_GID} 0750), "
        f"{secrets_path} ({STATE_UID}:{STATE_GID} 0600)"
    )


def _run_preflight(root: Path, bundle_dir: Path, *, min_free_disk_gb: float) -> None:
    _add_bundle_library(bundle_dir)
    from asr_deploy.preflight import preflight_main

    argv = ["--bundle-dir", str(bundle_dir)]
    if min_free_disk_gb != 50.0:
        argv.extend(["--min-free-disk-gb", str(min_free_disk_gb)])
    code = preflight_main(argv, default_bundle_dir=bundle_dir, printer=print)
    if code != 0:
        raise LaunchError("preflight failed; fix the reported checks before launching")


def _docker_image_exists(tag: str) -> bool:
    result = subprocess.run(
        ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.returncode == 0


def _required_images_for_enabled_models(bundle_dir: Path) -> list[str]:
    try:
        supervisor = tomllib.loads(
            (bundle_dir / "config" / "supervisor.toml").read_text(encoding="utf-8")
        )
        models = tomllib.loads(
            (bundle_dir / "config" / "models.toml").read_text(encoding="utf-8")
        )
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise LaunchError(f"cannot read rendered runtime configs: {exc}") from None
    images = supervisor.get("docker", {}).get("images")
    if not isinstance(images, dict):
        raise LaunchError("supervisor.toml is missing [docker.images]")
    needed = list(STACK_IMAGES)
    model_entries = models.get("models")
    if not isinstance(model_entries, list):
        raise LaunchError("models.toml has no [[models]] entries")
    for model in model_entries:
        if not isinstance(model, dict) or not model.get("enabled"):
            continue
        adapter = model.get("adapter")
        image = images.get(adapter) if isinstance(adapter, str) else None
        if not isinstance(image, str):
            raise LaunchError(
                f"enabled model {model.get('id')!r} has no pinned image for "
                f"adapter {adapter!r} in supervisor.toml"
            )
        if image not in needed:
            needed.append(image)
    return needed


def _ensure_images_loaded(root: Path, bundle_dir: Path, *, printer: Any) -> None:
    needed = _required_images_for_enabled_models(bundle_dir)
    manifest_path = bundle_dir / "bundle-manifest.json"
    try:
        bundle_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        image_entries = bundle_manifest["images"]
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise LaunchError(f"cannot read bundle image metadata: {exc}") from None
    archives: dict[str, Path] = {}
    for entry in image_entries:
        if isinstance(entry, dict):
            image = entry.get("image")
            rel = entry.get("file")
            if isinstance(image, str) and isinstance(rel, str):
                archives[image] = bundle_dir / rel

    for image in needed:
        archive = archives.get(image)
        if archive is None:
            raise LaunchError(
                f"required image {image} is not listed in bundle-manifest.json"
            )
        _check_regular_file(archive, f"image archive for {image}")

    missing = [image for image in needed if not _docker_image_exists(image)]
    if not missing:
        printer(f"[PASS] Required Docker images already loaded: {', '.join(needed)}")
        return
    for image in missing:
        archive = archives[image]
        printer(f"Loading Docker image {image} from {archive} ...")
        result = subprocess.run(["docker", "load", "-i", str(archive)], check=False)
        if result.returncode != 0:
            raise LaunchError(
                f"docker load failed for {image} (exit {result.returncode})"
            )
        if not _docker_image_exists(image):
            raise LaunchError(
                f"docker load completed but expected image {image} is not present"
            )
    still_missing = [image for image in needed if not _docker_image_exists(image)]
    if still_missing:
        raise LaunchError(
            "required Docker image(s) are still missing: " + ", ".join(still_missing)
        )
    printer(f"[PASS] Required Docker images loaded: {', '.join(needed)}")


def _load_runtime_ports(bundle_dir: Path) -> tuple[int, int]:
    gateway = tomllib.loads(
        (bundle_dir / "config" / "gateway.toml").read_text(encoding="utf-8")
    )
    server = gateway.get("server", {})
    ops = gateway.get("ops", {})
    api_port = server.get("port", 8080) if isinstance(server, dict) else 8080
    ops_port = ops.get("port", 9090) if isinstance(ops, dict) else 9090
    if not isinstance(api_port, int) or not isinstance(ops_port, int):
        raise LaunchError("gateway.toml server/ops port values must be integers")
    return api_port, ops_port


def _compose_command(root: Path, *args: str) -> list[str]:
    compose_file = root / "compose.runtime.yaml"
    return [
        "docker",
        "compose",
        "--project-directory",
        str(root),
        "-f",
        str(compose_file),
        *args,
    ]


def _start_stack(root: Path, bundle_dir: Path, *, timeout: float, printer: Any) -> None:
    compose_file = root / "compose.runtime.yaml"
    validation = subprocess.run(
        _compose_command(root, "config", "--quiet"), check=False
    )
    if validation.returncode != 0:
        raise LaunchError(
            f"docker compose config failed for {compose_file} "
            f"(exit {validation.returncode})"
        )
    command = _compose_command(root, "up", "-d", "--no-build", "gateway", "supervisor")
    printer("Starting stack: " + " ".join(command))
    result = subprocess.run(command, check=False)
    if result.returncode != 0:
        raise LaunchError(f"docker compose up failed (exit {result.returncode})")

    _add_bundle_library(bundle_dir)
    from asr_deploy.common import DeploymentError
    from asr_deploy.stack import http_status_probe, wait_for_ready

    api_port, ops_port = _load_runtime_ports(bundle_dir)
    ready_url = f"http://127.0.0.1:{ops_port}/readyz"
    printer(f"Waiting for gateway readiness at {ready_url} (timeout {timeout:g}s) ...")
    try:
        wait_for_ready(
            ready_url,
            timeout=timeout,
            interval=2.0,
            probe=http_status_probe,
        )
    except DeploymentError as exc:
        raise LaunchError(
            f"{exc}; inspect with `docker compose --project-directory {root} "
            f"-f {root / 'compose.runtime.yaml'} logs --tail 200 gateway supervisor`"
        ) from None
    printer("[PASS] Stack is ready.")
    printer(f"Public API: http://127.0.0.1:{api_port}/v1")
    printer(f"Ops readiness/metrics: http://127.0.0.1:{ops_port}/readyz")
    printer(
        "API keys are in "
        f"{bundle_dir / 'config' / 'secrets.toml'} ([api].keys)."
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify every bundled model and image, render stack-local configs, "
            "run preflight, and launch the offline ASR stack without host "
            "symlinks or /models mounts."
        )
    )
    parser.add_argument(
        "--stack-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="stack directory containing bundle/, models/, templates/, state/ "
        "(default: directory containing this script)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="verify bundle, model snapshots, and templates without writing or launching",
    )
    parser.add_argument(
        "--verify-model-hashes",
        action="store_true",
        help="also compute SHA-256 for every model file (slower; verifies transfer integrity)",
    )
    parser.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=50.0,
        help="passed to preflight; minimum free disk space on state and Docker root "
        "(default: 50)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=300.0,
        help="gateway readiness timeout in seconds (default: 300)",
    )
    args = parser.parse_args(argv)

    try:
        root = _real_root(args.stack_root)
        bundle_dir = root / "bundle"
        if bundle_dir.is_symlink() or not bundle_dir.is_dir():
            raise LaunchError(f"bundle directory is missing: {bundle_dir}")
        _add_bundle_library(bundle_dir)
        from asr_deploy.bundle import BundleError, verify_bundle

        print(f"Stack root: {root}")
        print("Verifying offline bundle layout, manifest, and SHA-256 checksums ...")
        try:
            manifest = verify_bundle(bundle_dir, allow_operator_configs=True)
        except BundleError as exc:
            raise LaunchError(str(exc)) from None
        print(
            f"[PASS] Bundle verified: version {manifest.get('version')}, "
            f"{len(manifest.get('images', []))} image archives"
        )

        _verify_model_snapshots(
            root, verify_hashes=args.verify_model_hashes, printer=print
        )
        rendered = _verify_template_contents(root, bundle_dir)

        if args.verify_only:
            print(
                "[PASS] Verification-only run complete; no runtime files were "
                "rendered and the stack was not started."
            )
            return 0

        _render_runtime_files(root, bundle_dir, rendered, printer=print)
        _prepare_runtime_permissions(root, bundle_dir, printer=print)
        _run_preflight(root, bundle_dir, min_free_disk_gb=args.min_free_disk_gb)
        _ensure_images_loaded(root, bundle_dir, printer=print)
        _start_stack(root, bundle_dir, timeout=args.timeout, printer=print)
        return 0
    except LaunchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
