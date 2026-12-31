#!/usr/bin/env python3
"""Verify and launch the minimal offline ASR stack.

This script lives at the root of the transferable stack directory, next to
``stack.toml``, ``templates/``, the existing ``models/`` directory, and the
Docker images already loaded on the air-gapped host. It reads gateway ports and
the model directory from ``stack.toml``, renders stack-local configs, checks
the existing model snapshots and Docker images, starts the Compose stack, and
waits for readiness.

The package ships code only: it never bundles or loads Docker images, model
weights, or secrets. Runtime secrets are generated once under ``config/`` and
preserved on later launches.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import secrets
import stat
import subprocess
import sys
import time
import tomllib
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

if sys.version_info < (3, 12):  # noqa: UP036 - host may run an older Python
    sys.exit(
        f"error: {Path(__file__).name} requires Python 3.12+; "
        f"found {sys.version_info.major}.{sys.version_info.minor}"
    )


sys.dont_write_bytecode = True  # keep the stack directory free of __pycache__

STACK_ROOT_PLACEHOLDER = "@STACK_ROOT@"
MODELS_DIR_PLACEHOLDER = "@MODELS_DIR@"
API_PORT_PLACEHOLDER = "@API_PORT@"
OPS_PORT_PLACEHOLDER = "@OPS_PORT@"
PLACEHOLDER_PATTERN = re.compile(r"@[A-Z][A-Z0-9_]*@")
STATE_UID = 10001
STATE_GID = 10001
TEMPLATE_FILES = {
    "gateway.toml": "gateway.toml",
    "supervisor.toml": "supervisor.toml",
    "models.toml": "models.toml",
    "compose.runtime.yaml": "compose.runtime.yaml",
}
STACK_IMAGES = ("asr-gateway:0.1.0", "asr-supervisor:0.1.0")


class LaunchError(Exception):
    """A configuration, verification, or launch step failed."""


class StackConfig:
    __slots__ = ("api_port", "models_dir", "ops_port")

    def __init__(self, *, api_port: int, ops_port: int, models_dir: Path) -> None:
        self.api_port = api_port
        self.ops_port = ops_port
        self.models_dir = models_dir


def _real_root(value: Path) -> Path:
    candidate = value.expanduser()
    if candidate.is_symlink():
        raise LaunchError(f"stack root must not be a symlink: {candidate}")
    candidate = candidate.resolve()
    if not candidate.is_dir():
        raise LaunchError(f"stack root does not exist or is not a directory: {candidate}")
    return candidate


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


def _int_port(value: Any, label: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise LaunchError(f"{label} must be an integer between 1 and 65535: {value!r}")
    if not 1 <= value <= 65535:
        raise LaunchError(f"{label} must be between 1 and 65535: {value}")
    return value


def _load_stack_config(root: Path) -> StackConfig:
    path = root / "stack.toml"
    _check_regular_file(path, "stack.toml")
    try:
        document = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise LaunchError(f"cannot parse stack.toml: {exc}") from None

    gateway = document.get("gateway")
    if not isinstance(gateway, dict):
        raise LaunchError("stack.toml is missing the [gateway] table")
    for key in ("api_port", "ops_port"):
        if key not in gateway:
            raise LaunchError(f"stack.toml [gateway] is missing {key}")
    api_port = _int_port(gateway["api_port"], "stack.toml [gateway].api_port")
    ops_port = _int_port(gateway["ops_port"], "stack.toml [gateway].ops_port")
    if api_port == ops_port:
        raise LaunchError(
            "stack.toml [gateway].api_port and ops_port must be distinct: "
            f"{api_port}"
        )

    paths = document.get("paths")
    if not isinstance(paths, dict):
        raise LaunchError("stack.toml is missing the [paths] table")
    raw_models_dir = paths.get("models_dir")
    if not isinstance(raw_models_dir, str) or not raw_models_dir.strip():
        raise LaunchError("stack.toml [paths].models_dir must be a non-empty string")
    models_dir = Path(raw_models_dir).expanduser()
    if not models_dir.is_absolute():
        models_dir = root / models_dir
    return StackConfig(
        api_port=api_port,
        ops_port=ops_port,
        models_dir=models_dir.resolve(),
    )


def _render_text(
    template: Path,
    root: Path,
    label: str,
    config: StackConfig,
) -> str:
    _check_regular_file(template, label)
    text = template.read_text(encoding="utf-8")
    rendered = (
        text.replace(STACK_ROOT_PLACEHOLDER, str(root))
        .replace(MODELS_DIR_PLACEHOLDER, str(config.models_dir))
        .replace(API_PORT_PLACEHOLDER, str(config.api_port))
        .replace(OPS_PORT_PLACEHOLDER, str(config.ops_port))
    )
    match = PLACEHOLDER_PATTERN.search(rendered)
    if match is not None:
        raise LaunchError(
            f"unexpanded placeholder {match.group(0)} remains in {template}"
        )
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


def _validate_rendered_ports(
    rendered: dict[str, str], api_port: int, ops_port: int
) -> None:
    gateway = tomllib.loads(rendered["gateway.toml"])
    server = gateway.get("server")
    ops = gateway.get("ops")
    rendered_api = server.get("port") if isinstance(server, dict) else None
    rendered_ops = ops.get("port") if isinstance(ops, dict) else None
    if rendered_api != api_port or isinstance(rendered_api, bool):
        raise LaunchError(
            f"rendered gateway.toml [server].port {rendered_api!r} does not match "
            f"stack.toml api_port {api_port}"
        )
    if rendered_ops != ops_port or isinstance(rendered_ops, bool):
        raise LaunchError(
            f"rendered gateway.toml [ops].port {rendered_ops!r} does not match "
            f"stack.toml ops_port {ops_port}"
        )

    compose_text = rendered["compose.runtime.yaml"]
    ops_port_match = re.search(
        r"--ops-port\s*\n\s*-\s*[\"']?(\d+)[\"']?", compose_text
    )
    if ops_port_match is None or int(ops_port_match.group(1)) != ops_port:
        raise LaunchError(
            "rendered compose.runtime.yaml --ops-port does not match stack.toml "
            f"ops_port {ops_port}"
        )
    expected_fragments = (
        (f'"{api_port}:{api_port}"', "gateway public API port mapping"),
        (
            f'"127.0.0.1:{ops_port}:{ops_port}"',
            "gateway localhost ops port mapping",
        ),
        (
            f"http://127.0.0.1:{ops_port}/readyz",
            "gateway readiness healthcheck URL",
        ),
    )
    for fragment, label in expected_fragments:
        if fragment not in compose_text:
            raise LaunchError(
                f"rendered compose.runtime.yaml {label} does not match stack.toml "
                f"ports ({api_port}, {ops_port})"
            )


def _verify_template_contents(root: Path, config: StackConfig) -> dict[str, str]:
    templates_dir = root / "templates"
    _reject_symlinks(templates_dir, "Template directory")
    rendered: dict[str, str] = {}
    for source_name, destination_name in TEMPLATE_FILES.items():
        rendered[destination_name] = _render_text(
            templates_dir / source_name,
            root,
            f"template {source_name}",
            config,
        )

    for name in ("gateway.toml", "supervisor.toml", "models.toml"):
        try:
            tomllib.loads(rendered[name])
        except tomllib.TOMLDecodeError as exc:
            raise LaunchError(f"rendered template {name} is invalid TOML: {exc}") from None

    _validate_rendered_ports(rendered, config.api_port, config.ops_port)

    compose_text = rendered["compose.runtime.yaml"]
    for expected in (
        "asr-supervisor:0.1.0",
        "asr-gateway:0.1.0",
        "pull_policy: never",
        f"{root / 'state'}:{root / 'state'}",
        f"{config.models_dir}:{config.models_dir}:ro",
        "asr_edge:",
        "      - asr_edge\n",
    ):
        if expected not in compose_text:
            raise LaunchError(
                f"compose.runtime.yaml template is missing expected content: {expected}"
            )
    return rendered


def _verify_models(
    config: StackConfig, models_text: str, *, printer: Callable[[str], None]
) -> None:
    models = tomllib.loads(models_text)
    entries = models.get("models")
    if not isinstance(entries, list):
        raise LaunchError("models.toml has no [[models]] entries")
    enabled_ids: list[str] = []
    missing: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict) or not entry.get("enabled"):
            continue
        model_id = entry.get("id")
        raw_path = entry.get("path")
        if not isinstance(model_id, str) or not isinstance(raw_path, str):
            raise LaunchError("enabled model entry is missing a string id/path")
        model_path = Path(raw_path)
        if not model_path.is_absolute() or not model_path.is_dir():
            missing.append(f"{model_id} ({model_path})")
            continue
        enabled_ids.append(model_id)
    if missing:
        raise LaunchError(
            "existing model snapshot directory missing for "
            f"stack.toml models_dir {config.models_dir}: " + ", ".join(missing)
        )
    printer(
        "[PASS] Existing model snapshots present: "
        f"{len(enabled_ids)} enabled"
        + (f" ({', '.join(enabled_ids)})" if enabled_ids else "")
    )


def _required_images(rendered: dict[str, str]) -> list[str]:
    supervisor = tomllib.loads(rendered["supervisor.toml"])
    models = tomllib.loads(rendered["models.toml"])
    images = supervisor.get("docker", {}).get("images")
    if not isinstance(images, dict):
        raise LaunchError("supervisor.toml is missing [docker.images]")
    needed = list(STACK_IMAGES)
    entries = models.get("models")
    if not isinstance(entries, list):
        raise LaunchError("models.toml has no [[models]] entries")
    for model in entries:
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


def _docker_image_exists(tag: str) -> bool:
    try:
        result = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", tag],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    except FileNotFoundError:
        raise LaunchError("docker CLI not found on PATH") from None
    return result.returncode == 0


def _ensure_docker_images(
    rendered: dict[str, str], *, printer: Callable[[str], None]
) -> None:
    needed = _required_images(rendered)
    missing = [image for image in needed if not _docker_image_exists(image)]
    if missing:
        raise LaunchError(
            "missing required Docker image(s): "
            + ", ".join(missing)
            + "; this code-only stack does not ship images — load or rebuild them on "
            "the air-gapped host first"
        )
    printer(f"[PASS] Required Docker images already loaded: {', '.join(needed)}")


def _ensure_secrets(config_dir: Path, *, printer: Callable[[str], None]) -> None:
    path = config_dir / "secrets.toml"
    if path.is_symlink():
        raise LaunchError(f"runtime secrets file must not be a symlink: {path}")
    if path.is_file():
        return
    api_key = secrets.token_urlsafe(48)
    worker_token = secrets.token_urlsafe(48)
    admin_key = secrets.token_urlsafe(48)
    content = (
        "# Generated on first launch by launch_stack.py. Keep private (0600).\n"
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
    _write_atomic(path, content, 0o600)
    printer(f"[PASS] Generated runtime secrets: {path}")


def _render_runtime_files(
    root: Path,
    rendered: dict[str, str],
    *,
    printer: Callable[[str], None],
) -> None:
    config_dir = root / "config"
    config_dir.mkdir(parents=True, exist_ok=True)
    for name in ("gateway.toml", "supervisor.toml", "models.toml"):
        _write_atomic(config_dir / name, rendered[name], 0o644)
    _ensure_secrets(config_dir, printer=printer)
    _write_atomic(root / "compose.runtime.yaml", rendered["compose.runtime.yaml"], 0o644)
    printer(f"[PASS] Rendered runtime configs under {root}")


def _ensure_model_permissions(models_dir: Path) -> None:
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


def _prepare_runtime_permissions(
    root: Path, config: StackConfig, *, printer: Callable[[str], None]
) -> None:
    if os.geteuid() != 0:
        raise LaunchError(
            "launching requires root so the state directory and secrets file can be "
            f"owned by UID {STATE_UID}; run: sudo python3 {Path(__file__).resolve()}"
        )

    _ensure_model_permissions(config.models_dir)
    state_dir = root / "state"
    if state_dir.is_symlink():
        raise LaunchError(f"state directory must not be a symlink: {state_dir}")
    state_dir.mkdir(parents=True, exist_ok=True)
    os.chown(state_dir, STATE_UID, STATE_GID)
    os.chmod(state_dir, 0o750)

    secrets_path = root / "config" / "secrets.toml"
    os.chown(secrets_path, STATE_UID, STATE_GID)
    os.chmod(secrets_path, 0o600)
    printer(
        f"[PASS] Runtime permissions: {state_dir} ({STATE_UID}:{STATE_GID} 0750), "
        f"{secrets_path} ({STATE_UID}:{STATE_GID} 0600)"
    )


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


def _probe_ready(url: str) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=2) as response:
            if response.status == 200:
                return None
            return f"HTTP {response.status}"
    except urllib.error.HTTPError as exc:
        return f"HTTP {exc.code}"
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", exc)
        return f"unreachable: {reason}"


def _wait_for_ready(
    url: str,
    *,
    timeout: float,
    interval: float = 2.0,
    probe: Callable[[str], str | None] = _probe_ready,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    deadline = clock() + timeout
    last_reason: str | None = "no response"
    while True:
        last_reason = probe(url)
        if last_reason is None:
            return
        remaining = deadline - clock()
        if remaining <= 0:
            break
        sleep(min(interval, remaining))
    raise LaunchError(
        f"stack did not become ready at {url} within {timeout:g}s "
        f"(last check: {last_reason})"
    )


def _compose_published_port(
    root: Path, service: str, container_port: int
) -> str | None:
    result = subprocess.run(
        _compose_command(root, "port", service, str(container_port)),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[0] if lines else None


def _verify_published_ports(root: Path, config: StackConfig) -> None:
    missing = [
        port
        for port in (config.api_port, config.ops_port)
        if _compose_published_port(root, "gateway", port) is None
    ]
    if missing:
        raise LaunchError(
            "gateway container did not publish host port(s): "
            + ", ".join(str(port) for port in missing)
            + "; Docker only publishes ports through a non-internal network. "
            "Ensure gateway is attached to asr_edge in "
            "templates/compose.runtime.yaml, then run "
            f"`docker compose --project-directory {root} "
            f"-f {root / 'compose.runtime.yaml'} down --timeout 30` and launch again"
        )


def _start_stack(
    root: Path, config: StackConfig, *, timeout: float, printer: Callable[[str], None]
) -> None:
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

    _verify_published_ports(root, config)

    ready_url = f"http://127.0.0.1:{config.ops_port}/readyz"
    printer(f"Waiting for gateway readiness at {ready_url} (timeout {timeout:g}s) ...")
    try:
        _wait_for_ready(ready_url, timeout=timeout)
    except LaunchError as exc:
        raise LaunchError(
            f"{exc}; inspect with `docker compose --project-directory {root} "
            f"-f {root / 'compose.runtime.yaml'} logs --tail 200 gateway supervisor`"
        ) from None
    printer("[PASS] Stack is ready.")
    printer(f"Public API: http://127.0.0.1:{config.api_port}/v1")
    printer(f"Ops readiness/metrics: http://127.0.0.1:{config.ops_port}/readyz")
    printer(f"API keys are in {root / 'config' / 'secrets.toml'} ([api].keys).")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Read ports and models_dir from stack.toml, render stack-local configs, "
            "verify existing models and Docker images, and launch the offline ASR "
            "stack without shipping images or weights."
        )
    )
    parser.add_argument(
        "--stack-root",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="stack directory containing stack.toml, templates/, and models/ "
        "(default: directory containing this script)",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help=(
            "verify stack.toml, templates, and existing model snapshots without "
            "writing or launching"
        ),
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
        config = _load_stack_config(root)
        rendered = _verify_template_contents(root, config)
        _verify_models(config, rendered["models.toml"], printer=print)

        if args.verify_only:
            print(
                "[PASS] Verification-only run complete; no runtime files were "
                "rendered and the stack was not started."
            )
            return 0

        _render_runtime_files(root, rendered, printer=print)
        _prepare_runtime_permissions(root, config, printer=print)
        _ensure_docker_images(rendered, printer=print)
        _start_stack(root, config, timeout=args.timeout, printer=print)
        return 0
    except LaunchError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
