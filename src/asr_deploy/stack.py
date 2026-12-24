"""Target-host image loading and Compose stack lifecycle operations."""

from __future__ import annotations

import argparse
import os
import stat
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr_deploy.bundle import (
    IMAGES,
    BundleError,
    verify_bundle,
)
from asr_deploy.common import (
    CommandResult,
    CommandRunner,
    DeploymentError,
    load_toml_file,
    run_command,
)

DEFAULT_GATEWAY_PORT = 8080
DEFAULT_OPS_PORT = 9090
DEFAULT_STATE_UID = 10001
DEFAULT_STATE_GID = 10001
DEFAULT_STATE_MODE = 0o750
DEFAULT_READINESS_TIMEOUT = 300.0
DEFAULT_READINESS_POLL_INTERVAL = 2.0
DEFAULT_LOGS_TAIL = 200
DEFAULT_STOP_TIMEOUT = 30
STACK_SERVICES = ("gateway", "supervisor")
REQUIRED_STACK_IMAGES = ("asr-gateway:0.1.0", "asr-supervisor:0.1.0")


@dataclass(frozen=True)
class StackConfig:
    """Host-visible stack settings resolved from the bundle configs."""

    state_directory: Path
    api_port: int
    ops_port: int


@dataclass(frozen=True)
class BundleImage:
    key: str
    image: str
    archive_name: str
    path: Path


def _resolve_bundle_dir(bundle_dir: Path) -> Path:
    bundle_dir = bundle_dir.resolve()
    if not bundle_dir.is_dir():
        raise DeploymentError(f"bundle directory does not exist: {bundle_dir}")
    return bundle_dir


def _require_file(path: Path, label: str, hint: str) -> None:
    if not path.is_file():
        raise DeploymentError(f"{label} is missing: {path}; {hint}")


def require_compose_file(bundle_dir: Path) -> Path:
    path = bundle_dir / "compose.yaml"
    _require_file(
        path,
        "Compose file",
        "restore the offline bundle or run scripts/verify_bundle.py --bundle-dir "
        f"{bundle_dir}",
    )
    return path


def compose_command(bundle_dir: Path, *args: str) -> list[str]:
    """Build a direct Compose invocation using the bundle project directory."""

    bundle_dir = bundle_dir.resolve()
    return [
        "docker",
        "compose",
        "--project-directory",
        str(bundle_dir),
        "-f",
        str(bundle_dir / "compose.yaml"),
        *args,
    ]


def load_stack_config(bundle_dir: Path) -> StackConfig:
    """Read the gateway/supervisor configs for state path and published ports."""

    bundle_dir = bundle_dir.resolve()
    config_dir = bundle_dir / "config"
    gateway_path = config_dir / "gateway.toml"
    supervisor_path = config_dir / "supervisor.toml"
    _require_file(
        gateway_path,
        "Gateway configuration",
        "copy config/gateway.example.toml to config/gateway.toml and edit paths/keys",
    )
    _require_file(
        supervisor_path,
        "Supervisor configuration",
        "copy config/supervisor.example.toml to config/supervisor.toml",
    )
    gateway = load_toml_file(gateway_path, "gateway configuration")
    supervisor = load_toml_file(supervisor_path, "supervisor configuration")

    gateway_state = _config_state_directory(gateway, gateway_path)
    supervisor_state = _config_state_directory(supervisor, supervisor_path)
    if gateway_state != supervisor_state:
        raise DeploymentError(
            f"gateway [state] directory {gateway_state} and supervisor [state] "
            f"directory {supervisor_state} must match; both services share one "
            "state mount"
        )
    api_port = _config_port(gateway, "server", DEFAULT_GATEWAY_PORT, gateway_path)
    ops_port = _config_port(gateway, "ops", DEFAULT_OPS_PORT, gateway_path)
    return StackConfig(
        state_directory=gateway_state,
        api_port=api_port,
        ops_port=ops_port,
    )


def _config_state_directory(raw: dict[str, Any], path: Path) -> Path:
    state = raw.get("state")
    if not isinstance(state, dict):
        raise DeploymentError(
            f"invalid gateway/supervisor configuration {path}: missing [state] "
            'table with an absolute directory = "/var/lib/asr"'
        )
    directory = state.get("directory")
    if not isinstance(directory, str) or not directory.strip():
        raise DeploymentError(
            f"invalid configuration {path}: [state] directory must be a non-empty "
            "absolute path"
        )
    candidate = Path(directory)
    if not candidate.is_absolute():
        raise DeploymentError(
            f"invalid configuration {path}: [state] directory {directory!r} must "
            "be absolute so it resolves identically on the host and in containers"
        )
    return candidate


def _config_port(
    raw: dict[str, Any], section: str, default: int, path: Path
) -> int:
    table = raw.get(section, {})
    if not isinstance(table, dict):
        raise DeploymentError(
            f"invalid configuration {path}: [{section}] must be a table"
        )
    value = table.get("port", default)
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 65535):
        raise DeploymentError(
            f"invalid configuration {path}: [{section}] port must be an integer "
            "in 1..65535"
        )
    return int(value)


def prepare_state_directory(
    path: Path,
    *,
    uid: int = DEFAULT_STATE_UID,
    gid: int = DEFAULT_STATE_GID,
    mode: int = DEFAULT_STATE_MODE,
) -> None:
    """Create the shared state directory and ensure gateway UID access.

    Existing directories already owned/moded correctly are left untouched, so a
    non-root operator in the docker group can restart a prepared stack. Any
    required ownership or mode change that fails explains the exact sudo
    install/chown/chmod command to run.
    """

    if path.is_symlink():
        raise DeploymentError(
            f"state directory must not be a symlink: {path}; point [state] "
            "directory at a real shared directory such as /var/lib/asr"
        )
    if path.exists() and not path.is_dir():
        raise DeploymentError(
            f"state path exists but is not a directory: {path}; choose a shared "
            "state directory such as /var/lib/asr"
        )
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise DeploymentError(
            f"cannot create state directory {path}: {exc}; prepare it with "
            f"`sudo install -d -o {uid} -g {gid} -m {mode:04o} {path}`"
        ) from None

    metadata = path.stat()
    if metadata.st_uid != uid or metadata.st_gid != gid:
        try:
            os.chown(path, uid, gid)
        except OSError as exc:
            raise DeploymentError(
                f"cannot set state directory {path} ownership to {uid}:{gid}: "
                f"{exc}; run `sudo chown {uid}:{gid} {path}` (or "
                f"`sudo install -d -o {uid} -g {gid} -m {mode:04o} {path}`) and retry"
            ) from None
    if stat.S_IMODE(path.stat().st_mode) != mode:
        try:
            os.chmod(path, mode)
        except OSError as exc:
            raise DeploymentError(
                f"cannot set state directory {path} mode to {mode:04o}: {exc}; "
                f"run `sudo chmod {mode:04o} {path}` and retry"
            ) from None


# -- image loading ----------------------------------------------------------


def bundle_images(bundle_dir: Path) -> list[BundleImage]:
    """Verify bundle layout/checksums and return the pinned image archives."""

    bundle_dir = _resolve_bundle_dir(bundle_dir)
    manifest = verify_bundle(bundle_dir, allow_operator_configs=True)
    version = manifest.get("version", "unknown")
    images: list[BundleImage] = []
    for spec in IMAGES:
        archive = bundle_dir / "images" / spec.archive_name
        if not archive.is_file():
            raise DeploymentError(
                f"bundle image archive is missing: {archive}; rebuild or restore "
                "the offline bundle"
            )
        images.append(
            BundleImage(
                key=spec.key,
                image=spec.image,
                archive_name=spec.archive_name,
                path=archive,
            )
        )
    if len(images) != len(IMAGES):
        raise DeploymentError(
            f"bundle {version} does not contain all {len(IMAGES)} pinned images"
        )
    return images


def load_images(
    bundle_dir: Path,
    *,
    runner: CommandRunner = run_command,
    printer: Callable[[str], None] = print,
    verify_only: bool = False,
    dry_run: bool = False,
) -> list[BundleImage]:
    """Verify bundle checksums then import each compressed image archive."""

    bundle_dir = _resolve_bundle_dir(bundle_dir)
    images = bundle_images(bundle_dir)
    printer(
        f"Verified bundle layout and SHA-256 checksums for {len(images)} images "
        f"in {bundle_dir}"
    )
    if verify_only:
        printer("Verification complete; no Docker commands were run.")
        return images
    if dry_run:
        for image in images:
            printer(f"docker load -i {image.path}")
        printer("Dry run complete; no images were loaded.")
        return images

    for image in images:
        result = runner(["docker", "load", "-i", str(image.path)])
        if result.returncode != 0:
            raise DeploymentError(
                f"docker load failed for {image.image} from {image.path.name} "
                f"(exit {result.returncode}): {result.detail or 'no diagnostic'}; "
                "run scripts/verify_bundle.py to check archive integrity"
            )
        inspect = runner(
            [
                "docker",
                "image",
                "inspect",
                "--format",
                "{{.Id}}",
                image.image,
            ]
        )
        if inspect.returncode != 0:
            raise DeploymentError(
                f"archive {image.archive_name} loaded but expected image "
                f"{image.image} is not present: "
                f"{inspect.detail or 'docker image inspect failed'}"
            )
        printer(f"Loaded {image.image} ({image.archive_name})")
    printer(f"Loaded all {len(images)} offline images.")
    return images


def ensure_stack_images_loaded(
    bundle_dir: Path, *, runner: CommandRunner = run_command
) -> None:
    result = runner(
        [
            "docker",
            "image",
            "inspect",
            "--format",
            "{{.Id}}",
            *REQUIRED_STACK_IMAGES,
        ]
    )
    if result.returncode != 0:
        raise DeploymentError(
            "required gateway/supervisor images are not loaded "
            f"({', '.join(REQUIRED_STACK_IMAGES)}): "
            f"{result.detail or 'docker image inspect failed'}; run "
            f"`python3 scripts/load_images.py --bundle-dir {bundle_dir}` first"
        )


# -- HTTP readiness ---------------------------------------------------------


def _ready_url(config: StackConfig, ops_url: str | None) -> str:
    base_url = (ops_url or f"http://127.0.0.1:{config.ops_port}").rstrip("/")
    return f"{base_url}/readyz"


def http_status_probe(url: str) -> tuple[int, str]:
    """Return (HTTP status or -1, body/diagnostic) for one readiness probe."""

    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=5.0) as response:
            body = response.read().decode("utf-8", errors="replace")
            return int(response.status), body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        return int(exc.code), body
    except (urllib.error.URLError, OSError) as exc:
        reason = getattr(exc, "reason", None)
        return -1, str(reason if reason is not None else exc)


def wait_for_ready(
    url: str,
    *,
    timeout: float,
    interval: float = DEFAULT_READINESS_POLL_INTERVAL,
    probe: Callable[[str], tuple[int, str]] = http_status_probe,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[int, str]:
    """Poll a readiness URL until HTTP 200 or timeout."""

    if timeout < 0:
        raise DeploymentError("readiness timeout must be non-negative")
    if interval <= 0:
        raise DeploymentError("readiness poll interval must be greater than zero")
    deadline = clock() + timeout
    last_status = -1
    last_body = ""
    while True:
        try:
            status, body = probe(url)
        except OSError as exc:
            status, body = -1, str(exc)
        if status == 200:
            return status, body
        last_status, last_body = status, body
        if clock() >= deadline:
            diagnostic = last_body.strip()[:300] or "no response body"
            status_text = (
                f"HTTP {last_status}" if last_status >= 0 else "unreachable"
            )
            raise DeploymentError(
                f"stack did not become ready at {url} within {timeout:g}s "
                f"(last check: {status_text}: {diagnostic}); inspect "
                "`scripts/status_stack.py` and `scripts/logs_stack.py --tail 200`"
            )
        sleep(interval)


# -- stack lifecycle --------------------------------------------------------


def start_stack(
    bundle_dir: Path,
    *,
    runner: CommandRunner = run_command,
    printer: Callable[[str], None] = print,
    state_preparer: Callable[[Path], None] = prepare_state_directory,
    timeout: float = DEFAULT_READINESS_TIMEOUT,
    poll_interval: float = DEFAULT_READINESS_POLL_INTERVAL,
    ops_url: str | None = None,
    probe: Callable[[str], tuple[int, str]] = http_status_probe,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> StackConfig:
    """Prepare state, start only gateway + supervisor, and wait for readiness."""

    bundle_dir = _resolve_bundle_dir(bundle_dir)
    require_compose_file(bundle_dir)
    config = load_stack_config(bundle_dir)
    state_preparer(config.state_directory)
    printer(f"State directory ready: {config.state_directory}")
    ensure_stack_images_loaded(bundle_dir, runner=runner)
    command = compose_command(
        bundle_dir, "up", "-d", "--no-build", "gateway", "supervisor"
    )
    printer(
        "Starting gateway and supervisor through Compose: "
        + " ".join(command)
    )
    result = runner(command)
    if result.returncode != 0:
        raise DeploymentError(
            f"docker compose up failed (exit {result.returncode}): "
            f"{result.detail or 'no diagnostic'}; inspect "
            f"`scripts/logs_stack.py --bundle-dir {bundle_dir} --tail 200` and "
            "`docker compose --project-directory "
            f"{bundle_dir} -f {bundle_dir / 'compose.yaml'} ps`"
        )
    if result.stdout.strip():
        printer(result.stdout.strip())
    ready_url = _ready_url(config, ops_url)
    printer(f"Waiting for gateway readiness at {ready_url} (timeout {timeout:g}s) ...")
    wait_for_ready(
        ready_url,
        timeout=timeout,
        interval=poll_interval,
        probe=probe,
        clock=clock,
        sleep=sleep,
    )
    printer("Stack is ready.")
    printer(f"Public API: http://127.0.0.1:{config.api_port}/v1")
    printer(f"Ops readiness/metrics: http://127.0.0.1:{config.ops_port}/readyz")
    printer(
        "Next: `python3 scripts/status_stack.py --bundle-dir "
        f"{bundle_dir}` or `python3 scripts/logs_stack.py --bundle-dir "
        f"{bundle_dir} --follow`"
    )
    return config


def stop_stack(
    bundle_dir: Path,
    *,
    runner: CommandRunner = run_command,
    printer: Callable[[str], None] = print,
    timeout_seconds: int = DEFAULT_STOP_TIMEOUT,
) -> None:
    """Stop and remove gateway + supervisor; supervisor stops managed workers."""

    bundle_dir = _resolve_bundle_dir(bundle_dir)
    if timeout_seconds < 0:
        raise DeploymentError("stop timeout must be non-negative")
    require_compose_file(bundle_dir)
    command = compose_command(
        bundle_dir, "down", "--timeout", str(timeout_seconds)
    )
    printer("Stopping stack: " + " ".join(command))
    result = runner(command)
    if result.stdout.strip():
        printer(result.stdout.strip())
    if result.returncode != 0:
        raise DeploymentError(
            f"docker compose down failed (exit {result.returncode}): "
            f"{result.detail or 'no diagnostic'}; check `scripts/status_stack.py` "
            "and stop remaining containers explicitly if needed"
        )
    printer(
        "Stack stopped. Shared state under the configured [state] directory and "
        "secrets/configs are preserved; supervisor shutdown removes managed workers."
    )


def status_stack(
    bundle_dir: Path,
    *,
    runner: CommandRunner = run_command,
    printer: Callable[[str], None] = print,
    ops_url: str | None = None,
    probe: Callable[[str], tuple[int, str]] = http_status_probe,
) -> bool:
    """Show Compose container status and gateway readiness; return healthy."""

    bundle_dir = _resolve_bundle_dir(bundle_dir)
    require_compose_file(bundle_dir)
    config = load_stack_config(bundle_dir)
    command = compose_command(bundle_dir, "ps", "--all")
    result = runner(command)
    if result.returncode != 0:
        raise DeploymentError(
            f"docker compose ps failed (exit {result.returncode}): "
            f"{result.detail or 'no diagnostic'}"
        )
    output = result.stdout.strip()
    printer(output if output else "(no gateway/supervisor containers reported)")
    ready_url = _ready_url(config, ops_url)
    try:
        status_code, body = probe(ready_url)
    except OSError as exc:
        status_code, body = -1, str(exc)
    if status_code == 200:
        printer(f"Gateway readiness: ready ({ready_url})")
        return True
    if status_code >= 0:
        detail = body.strip()[:500] or "no response body"
        printer(f"Gateway readiness: NOT READY (HTTP {status_code} at {ready_url}): {detail}")
    else:
        printer(f"Gateway readiness: unreachable at {ready_url}: {body}")
    return False


def logs_stack(
    bundle_dir: Path,
    *,
    runner: CommandRunner = run_command,
    printer: Callable[[str], None] = print,
    services: Sequence[str] = STACK_SERVICES,
    tail: int = DEFAULT_LOGS_TAIL,
    follow: bool = False,
    since: str | None = None,
    timestamps: bool = False,
    no_color: bool = True,
) -> None:
    """Show gateway/supervisor logs through Compose."""

    bundle_dir = _resolve_bundle_dir(bundle_dir)
    require_compose_file(bundle_dir)
    if tail < 0:
        raise DeploymentError("--tail must be non-negative")
    selected = tuple(services)
    if not selected:
        raise DeploymentError("at least one service (gateway, supervisor) is required")
    for service in selected:
        if service not in STACK_SERVICES:
            raise DeploymentError(
                f"unknown stack service {service!r}; choose from: "
                + ", ".join(STACK_SERVICES)
            )
    options: list[str] = ["logs", "--tail", str(tail)]
    if follow:
        options.append("--follow")
    if timestamps:
        options.append("--timestamps")
    if no_color:
        options.append("--no-color")
    if since:
        options.extend(["--since", since])
    options.extend(selected)
    command = compose_command(bundle_dir, *options)
    result = runner(command)
    if result.stdout:
        printer(result.stdout.rstrip("\n"))
    if result.returncode != 0:
        raise DeploymentError(
            f"docker compose logs failed (exit {result.returncode}): "
            f"{result.detail or 'no diagnostic'}"
        )


def _streaming_logs_runner(args: Sequence[str]) -> CommandResult:
    """Run logs with inherited stdio so --follow streams until Ctrl-C."""

    try:
        completed = subprocess.run(list(args), check=False)
    except FileNotFoundError:
        return CommandResult(127, "", f"{args[0]}: command not found")
    except KeyboardInterrupt:
        return CommandResult(0, "", "")
    return CommandResult(completed.returncode, "", "")


# -- CLIs -------------------------------------------------------------------


def _bundle_arg(parser: argparse.ArgumentParser, default_bundle_dir: Path) -> None:
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=default_bundle_dir,
        help=f"offline bundle root directory (default: {default_bundle_dir})",
    )


def _resolve_cli_bundle(value: Path) -> Path:
    return value if value.is_absolute() else Path.cwd() / value


def load_images_main(
    argv: Sequence[str] | None = None,
    *,
    default_bundle_dir: Path,
    printer: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Verify the offline bundle layout and SHA-256 checksums, then load "
            "every compressed image tarball with `docker load` and confirm the "
            "expected pinned image tags exist. Use --verify-only or --dry-run to "
            "check without Docker."
        )
    )
    _bundle_arg(parser, default_bundle_dir)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--verify-only",
        action="store_true",
        help="verify layout and checksums only; do not invoke Docker",
    )
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="verify layout/checksums and print docker load commands without loading",
    )
    args = parser.parse_args(argv)
    try:
        load_images(
            _resolve_cli_bundle(args.bundle_dir),
            printer=printer,
            verify_only=args.verify_only,
            dry_run=args.dry_run,
        )
    except (DeploymentError, BundleError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def start_stack_main(
    argv: Sequence[str] | None = None,
    *,
    default_bundle_dir: Path,
    printer: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Prepare the shared state directory, load-check the gateway and "
            "supervisor images, start ONLY the gateway and supervisor Compose "
            "services, and wait for gateway /readyz readiness. Restart policies "
            "recover the stack after a host reboot."
        )
    )
    _bundle_arg(parser, default_bundle_dir)
    parser.add_argument(
        "--timeout",
        type=float,
        default=DEFAULT_READINESS_TIMEOUT,
        help=f"readiness wait timeout in seconds (default: {DEFAULT_READINESS_TIMEOUT:g})",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=DEFAULT_READINESS_POLL_INTERVAL,
        help=f"readiness poll interval in seconds (default: {DEFAULT_READINESS_POLL_INTERVAL:g})",
    )
    parser.add_argument(
        "--ops-url",
        default=None,
        help="override gateway ops base URL (default: http://127.0.0.1:<ops port>)",
    )
    args = parser.parse_args(argv)
    if args.timeout < 0:
        parser.error("--timeout must be non-negative")
    if args.poll_interval <= 0:
        parser.error("--poll-interval must be greater than zero")
    try:
        start_stack(
            _resolve_cli_bundle(args.bundle_dir),
            printer=printer,
            timeout=args.timeout,
            poll_interval=args.poll_interval,
            ops_url=args.ops_url,
        )
    except DeploymentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def stop_stack_main(
    argv: Sequence[str] | None = None,
    *,
    default_bundle_dir: Path,
    printer: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Stop and remove only the gateway and supervisor Compose services "
            "(`docker compose down`). Graceful supervisor shutdown removes its "
            "managed worker containers; shared state and secrets are preserved."
        )
    )
    _bundle_arg(parser, default_bundle_dir)
    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_STOP_TIMEOUT,
        help=f"shutdown timeout seconds passed to Compose (default: {DEFAULT_STOP_TIMEOUT})",
    )
    args = parser.parse_args(argv)
    if args.timeout < 0:
        parser.error("--timeout must be non-negative")
    try:
        stop_stack(
            _resolve_cli_bundle(args.bundle_dir),
            printer=printer,
            timeout_seconds=args.timeout,
        )
    except DeploymentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def status_stack_main(
    argv: Sequence[str] | None = None,
    *,
    default_bundle_dir: Path,
    printer: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Show gateway/supervisor Compose container status and probe gateway "
            "/readyz. Exits 0 only when Compose reports successfully and "
            "readiness returns HTTP 200."
        )
    )
    _bundle_arg(parser, default_bundle_dir)
    parser.add_argument(
        "--ops-url",
        default=None,
        help="override gateway ops base URL (default: http://127.0.0.1:<ops port>)",
    )
    args = parser.parse_args(argv)
    try:
        healthy = status_stack(
            _resolve_cli_bundle(args.bundle_dir),
            printer=printer,
            ops_url=args.ops_url,
        )
    except DeploymentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0 if healthy else 1


def logs_stack_main(
    argv: Sequence[str] | None = None,
    *,
    default_bundle_dir: Path,
    printer: Callable[[str], None] = print,
) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Show gateway and supervisor logs through Compose. For per-model "
            "worker logs use `docker logs <worker-container>` filtered by the "
            "asr.managed=true and asr.stack=stt-server labels."
        )
    )
    _bundle_arg(parser, default_bundle_dir)
    parser.add_argument(
        "--follow",
        action="store_true",
        help="stream logs until interrupted (Ctrl-C)",
    )
    parser.add_argument(
        "--tail",
        type=int,
        default=DEFAULT_LOGS_TAIL,
        help=f"lines per service (default: {DEFAULT_LOGS_TAIL})",
    )
    parser.add_argument(
        "--since",
        default=None,
        help="Compose timestamp or relative window such as 30m",
    )
    parser.add_argument(
        "--timestamps",
        action="store_true",
        help="include timestamps",
    )
    parser.add_argument(
        "services",
        nargs="*",
        default=None,
        help="services to show (default: gateway supervisor)",
    )
    args = parser.parse_args(argv)
    if args.tail < 0:
        parser.error("--tail must be non-negative")
    selected = tuple(args.services) if args.services else STACK_SERVICES
    for service in selected:
        if service not in STACK_SERVICES:
            parser.error(
                f"unknown stack service {service!r}; choose from: "
                + ", ".join(STACK_SERVICES)
            )
    try:
        logs_stack(
            _resolve_cli_bundle(args.bundle_dir),
            printer=printer,
            runner=_streaming_logs_runner,
            services=selected,
            tail=args.tail,
            follow=args.follow,
            since=args.since,
            timestamps=args.timestamps,
        )
    except DeploymentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


__all__ = [
    "BundleImage",
    "DEFAULT_OPS_PORT",
    "DEFAULT_STATE_GID",
    "DEFAULT_STATE_MODE",
    "DEFAULT_STATE_UID",
    "StackConfig",
    "bundle_images",
    "compose_command",
    "ensure_stack_images_loaded",
    "http_status_probe",
    "load_images",
    "load_images_main",
    "load_stack_config",
    "logs_stack",
    "logs_stack_main",
    "prepare_state_directory",
    "start_stack",
    "start_stack_main",
    "status_stack",
    "status_stack_main",
    "stop_stack",
    "stop_stack_main",
    "wait_for_ready",
]
