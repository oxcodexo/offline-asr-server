"""Read-only target-host preflight validation for the offline ASR deployment.

The checks are written with only the Python standard library and use the
shared pure-stdlib model manifest validator. Host facts are collected through
``PreflightProbes`` so the same checks can be exercised with fakes or with the
``--dry-run`` simulated host without Docker or a GPU.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import socket
import stat
import sys
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from asr_deploy.bundle import IMAGES
from asr_deploy.common import CommandResult, DeploymentError, format_bytes, run_command
from asr_gateway.manifest import (
    ADAPTERS,
    Manifest,
    ManifestError,
    load_manifest,
    validate_manifest,
    validate_model_reference,
)

DEFAULT_EXPECTED_GPUS = 2
DEFAULT_MIN_FREE_DISK_GB = 50.0
DEFAULT_EXPECTED_SECRETS_UID = 10001
DEFAULT_SERVER_PORT = 8080
DEFAULT_OPS_PORT = 9090
DEFAULT_STATE_DIRECTORY = "/var/lib/asr"
REQUIRED_DRIVER_MAJOR = 580
REQUIRED_CUDA_MAJOR = 13
DEFAULT_DOCKER_ROOT = "/var/lib/docker"
DOCKER_IMAGES = frozenset(spec.image for spec in IMAGES)
WORKER_IMAGES = frozenset(spec.image for spec in IMAGES if spec.key.startswith("worker-"))

# Mirrors the supervisor's built-in adapter -> image allowlist. Kept local so
# preflight never needs the supervisor's pydantic runtime dependencies.
DEFAULT_IMAGE_ALLOWLIST: dict[str, str] = {
    "fake": "asr/worker-fake:0.1.0",
    "fihria": "asr/worker-qwen-hf:0.1.0",
    "moulsot": "asr/worker-qwen-hf:0.1.0",
    "voxtral-vllm": "asr/worker-vllm:0.35.0",
    "voxtral-realtime": "asr/worker-transformers5:0.1.0",
    "hf-generic": "asr/worker-transformers5:0.1.0",
}


@dataclass(frozen=True)
class FileStat:
    """The subset of stat metadata preflight needs."""

    mode: int
    uid: int
    gid: int
    is_regular: bool


class PreflightProbes:
    """Host fact collection boundary; override methods for tests or dry runs."""

    def read_text(self, path: Path) -> str:
        return path.read_text(encoding="utf-8")

    def stat(self, path: Path) -> FileStat | None:
        try:
            result = path.lstat()
        except OSError:
            return None
        return FileStat(
            mode=stat.S_IMODE(result.st_mode),
            uid=result.st_uid,
            gid=result.st_gid,
            is_regular=stat.S_ISREG(result.st_mode),
        )

    def run(self, args: Sequence[str], *, timeout: float = 20.0) -> CommandResult:
        return run_command(args, timeout=timeout)

    def disk_free_bytes(self, path: Path) -> int:
        candidate = path
        while not candidate.exists() and candidate != candidate.parent:
            candidate = candidate.parent
        return shutil.disk_usage(candidate).free

    def port_available(self, host: str, port: int) -> tuple[bool, str]:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        try:
            with socket.socket(family, socket.SOCK_STREAM) as sock:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sock.bind((host, port))
        except OSError as exc:
            return False, exc.strerror or str(exc)
        return True, ""


class DryRunProbes(PreflightProbes):
    """Simulated healthy Ubuntu host for testing checks without Docker/GPU.

    Files inside the bundle are still read from the real filesystem so config,
    manifest, snapshot, and placeholder content checks remain meaningful.
    Permissions, OS release, Docker, GPU, disk, and port facts are simulated.
    """

    def __init__(self, *, expected_gpus: int = DEFAULT_EXPECTED_GPUS) -> None:
        self.expected_gpus = expected_gpus

    def read_text(self, path: Path) -> str:
        if path == Path("/etc/os-release"):
            return (
                'ID=ubuntu\n'
                'VERSION_ID="24.04"\n'
                'PRETTY_NAME="Ubuntu 24.04.1 LTS"\n'
            )
        return super().read_text(path)

    def stat(self, path: Path) -> FileStat | None:
        actual = super().stat(path)
        if actual is None:
            return None
        return FileStat(
            mode=0o600,
            uid=DEFAULT_EXPECTED_SECRETS_UID,
            gid=DEFAULT_EXPECTED_SECRETS_UID,
            is_regular=actual.is_regular,
        )

    def run(self, args: Sequence[str], *, timeout: float = 20.0) -> CommandResult:
        command = list(args)
        if command[:2] == ["docker", "version"]:
            return CommandResult(0, "29.10.0\n", "")
        if command[:3] == ["docker", "compose", "version"]:
            return CommandResult(0, "2.40.3\n", "")
        if command[:2] == ["docker", "info"]:
            fmt = command[-1] if command else ""
            if "Runtimes" in fmt:
                runtimes = {
                    "runc": {"path": "runc"},
                    "nvidia": {"path": "nvidia-container-runtime"},
                }
                return CommandResult(0, json.dumps(runtimes) + "\n", "")
            if "DockerRootDir" in fmt:
                return CommandResult(0, "/var/lib/docker\n", "")
            return CommandResult(0, "29.10.0\n", "")
        if command[:1] == ["nvidia-smi"]:
            if any(arg.startswith("--query-gpu") for arg in command):
                lines = [
                    "NVIDIA H200, 580.65.06" for _ in range(self.expected_gpus)
                ]
                return CommandResult(0, "\n".join(lines) + "\n", "")
            return CommandResult(
                0,
                "| NVIDIA-SMI 580.65.06    Driver Version: 580.65.06 "
                "CUDA Version: 13.0 |\n",
                "",
            )
        if command[:1] == ["nvidia-ctk"]:
            return CommandResult(0, "NVIDIA Container Toolkit CLI version 1.18.0\n", "")
        if command[:1] == ["nvidia-container-cli"]:
            return CommandResult(0, "NVIDIA Container CLI 1.18.0\n", "")
        return CommandResult(0, "", "")

    def disk_free_bytes(self, path: Path) -> int:
        return 2 * 1024**4

    def port_available(self, host: str, port: int) -> tuple[bool, str]:
        return True, ""


@dataclass(frozen=True)
class PreflightOptions:
    bundle_dir: Path
    manifest_path: Path | None = None
    expected_gpus: int = DEFAULT_EXPECTED_GPUS
    min_free_disk_gb: float = DEFAULT_MIN_FREE_DISK_GB
    expected_secrets_uid: int = DEFAULT_EXPECTED_SECRETS_UID
    dry_run: bool = False

    @property
    def resolved_manifest_path(self) -> Path:
        if self.manifest_path is not None:
            return self.manifest_path
        return self.bundle_dir / "config" / "models.toml"


@dataclass(frozen=True)
class CheckResult:
    name: str
    ok: bool
    message: str
    warning: bool = False


@dataclass(frozen=True)
class PreflightReport:
    checks: tuple[CheckResult, ...]

    @property
    def failures(self) -> tuple[CheckResult, ...]:
        return tuple(check for check in self.checks if not check.ok)

    @property
    def warnings(self) -> tuple[CheckResult, ...]:
        return tuple(check for check in self.checks if check.ok and check.warning)

    @property
    def ok(self) -> bool:
        return not self.failures


@dataclass(frozen=True)
class _GatewayConfig:
    server_port: int = DEFAULT_SERVER_PORT
    ops_port: int = DEFAULT_OPS_PORT
    state_directory: Path = Path(DEFAULT_STATE_DIRECTORY)


@dataclass(frozen=True)
class _SupervisorConfig:
    state_directory: Path | None = None
    images: dict[str, str] | None = None
    valid: bool = False


@dataclass(frozen=True)
class _GpuInfo:
    query_ok: bool
    query_error: str
    names: tuple[str, ...]
    driver_versions: tuple[str, ...]
    cuda: tuple[int, int] | None
    cuda_error: str


def run_preflight(
    options: PreflightOptions,
    *,
    probes: PreflightProbes | None = None,
    printer: Any = None,
) -> PreflightReport:
    """Evaluate all preflight checks and print one line per check."""

    print_line = print if printer is None else printer
    report = evaluate_preflight(options, probes=probes)
    for check in report.checks:
        if check.warning:
            tag = "WARN"
        elif check.ok:
            tag = "PASS"
        else:
            tag = "FAIL"
        print_line(f"[{tag}] {check.name}: {check.message}")
    if report.ok:
        print_line(
            f"Preflight passed: {len(report.checks)} checks, "
            f"{len(report.warnings)} warning(s)."
        )
    else:
        print_line(
            f"Preflight failed: {len(report.failures)} of {len(report.checks)} "
            "checks failed."
        )
    return report


def evaluate_preflight(
    options: PreflightOptions,
    *,
    probes: PreflightProbes | None = None,
) -> PreflightReport:
    active_probes = probes
    if active_probes is None:
        active_probes = (
            DryRunProbes(expected_gpus=options.expected_gpus)
            if options.dry_run
            else PreflightProbes()
        )

    checks: list[CheckResult] = []
    checks.append(_check_os(active_probes))

    gpu_info = _query_gpu_info(active_probes)
    checks.append(_check_driver_and_cuda(gpu_info))
    checks.append(_check_gpu_count(gpu_info, expected=options.expected_gpus))

    docker_check, docker_root = _check_docker_engine(active_probes)
    checks.append(docker_check)
    checks.append(_check_compose(active_probes))
    checks.append(_check_nvidia_runtime(active_probes))

    bundle_dir = options.bundle_dir
    gateway_check, gateway_config = _check_gateway_config(
        active_probes, bundle_dir
    )
    checks.append(gateway_check)
    supervisor_check, supervisor_config = _check_supervisor_config(
        active_probes, bundle_dir
    )
    checks.append(supervisor_check)
    if (
        supervisor_config.valid
        and supervisor_config.state_directory is not None
        and gateway_config.state_directory != supervisor_config.state_directory
    ):
        checks.append(
            CheckResult(
                "State directories",
                False,
                "gateway [state] directory "
                f"{gateway_config.state_directory} and supervisor [state] directory "
                f"{supervisor_config.state_directory} must match; Compose mounts "
                "one shared state path read-write in the gateway and read-only in "
                "the supervisor/workers",
            )
        )
    else:
        checks.append(
            CheckResult(
                "State directories",
                True,
                f"shared state path {gateway_config.state_directory}",
            )
        )

    checks.append(
        _check_disk_space(
            active_probes,
            state_directory=gateway_config.state_directory,
            docker_root=docker_root,
            min_free_gb=options.min_free_disk_gb,
        )
    )

    checks.append(
        _check_port(
            active_probes,
            name=f"Public API port {gateway_config.server_port}",
            host="0.0.0.0",
            port=gateway_config.server_port,
            setting="[server] port in config/gateway.toml (and the Compose port mapping)",
        )
    )
    checks.append(
        _check_port(
            active_probes,
            name=f"Localhost ops port {gateway_config.ops_port}",
            host="127.0.0.1",
            port=gateway_config.ops_port,
            setting="[ops] port in config/gateway.toml (and the Compose port mapping)",
        )
    )

    manifest_check, manifest = _check_manifest(options.resolved_manifest_path)
    checks.append(manifest_check)
    if manifest is not None:
        warnings = _manifest_warnings(manifest)
        if warnings:
            checks.append(
                CheckResult(
                    "Model manifest warnings",
                    True,
                    "; ".join(warnings),
                    warning=True,
                )
            )
    if manifest is not None and supervisor_config.valid:
        checks.append(
            _check_worker_image_allowlist(supervisor_config, manifest)
        )

    checks.append(
        _check_secrets(
            active_probes,
            bundle_dir / "config" / "secrets.toml",
            expected_uid=options.expected_secrets_uid,
            manifest=manifest,
        )
    )
    return PreflightReport(tuple(checks))


# -- individual checks ------------------------------------------------------


def _check_os(probes: PreflightProbes) -> CheckResult:
    try:
        text = probes.read_text(Path("/etc/os-release"))
    except (OSError, UnicodeDecodeError) as exc:
        return CheckResult(
            "Ubuntu host",
            False,
            f"cannot read /etc/os-release: {exc}; this deployment requires an Ubuntu host",
        )
    values = _parse_os_release(text)
    os_id = values.get("ID", "").strip().lower()
    pretty = values.get("PRETTY_NAME", "").strip() or values.get("VERSION_ID", "")
    if os_id != "ubuntu":
        detected = pretty or os_id or "unknown distribution"
        return CheckResult(
            "Ubuntu host",
            False,
            f"target host must run Ubuntu (detected {detected}); this deployment "
            "baseline is an air-gapped Ubuntu host with Docker Engine and the "
            "NVIDIA Container Toolkit",
        )
    return CheckResult("Ubuntu host", True, pretty or "Ubuntu")


def _parse_os_release(text: str) -> dict[str, str]:
    values: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ('"', "'"):
            value = value[1:-1]
        values[key.strip()] = value
    return values


def _query_gpu_info(probes: PreflightProbes) -> _GpuInfo:
    query = probes.run(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version",
            "--format=csv,noheader",
        ]
    )
    if query.returncode != 0:
        detail = query.detail or "nvidia-smi returned no diagnostic"
        if query.returncode in (126, 127) or "not found" in detail.lower():
            detail = "nvidia-smi is not installed or not on PATH"
        return _GpuInfo(
            query_ok=False,
            query_error=detail,
            names=(),
            driver_versions=(),
            cuda=None,
            cuda_error="nvidia-smi query failed",
        )

    names: list[str] = []
    drivers: list[str] = []
    for line_number, raw_line in enumerate(query.stdout.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        fields = [field.strip() for field in line.split(",", 1)]
        if len(fields) != 2 or not fields[0] or not fields[1]:
            return _GpuInfo(
                query_ok=False,
                query_error=(
                    f"unexpected nvidia-smi query output on line {line_number}: "
                    f"{line!r}"
                ),
                names=(),
                driver_versions=(),
                cuda=None,
                cuda_error="nvidia-smi query output was malformed",
            )
        names.append(fields[0])
        drivers.append(fields[1])

    cuda: tuple[int, int] | None = None
    cuda_error = ""
    plain = probes.run(["nvidia-smi"])
    if plain.returncode != 0:
        cuda_error = plain.detail or "nvidia-smi failed"
    else:
        match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", plain.stdout)
        if match is None:
            cuda_error = "nvidia-smi output did not report a CUDA Version"
        else:
            cuda = (int(match.group(1)), int(match.group(2)))

    return _GpuInfo(
        query_ok=True,
        query_error="",
        names=tuple(names),
        driver_versions=tuple(drivers),
        cuda=cuda,
        cuda_error=cuda_error,
    )


def _check_driver_and_cuda(info: _GpuInfo) -> CheckResult:
    if not info.query_ok:
        return CheckResult(
            "NVIDIA driver/CUDA",
            False,
            f"{info.query_error}; install NVIDIA driver R580 or newer with the "
            "CUDA 13.x baseline and verify `nvidia-smi` on the Ubuntu host",
        )
    if not info.driver_versions:
        return CheckResult(
            "NVIDIA driver/CUDA",
            False,
            "nvidia-smi reported no GPUs; install the NVIDIA driver R580 or newer "
            "(CUDA 13.x baseline) and check the GPU driver/visibility",
        )

    parsed_drivers: list[tuple[int, str]] = []
    for driver in info.driver_versions:
        match = re.match(r"^(\d+)", driver)
        if match is None:
            return CheckResult(
                "NVIDIA driver/CUDA",
                False,
                f"cannot parse NVIDIA driver version {driver!r}; required R580+ "
                "with CUDA 13.x baseline",
            )
        parsed_drivers.append((int(match.group(1)), driver))

    oldest_major, oldest_version = min(parsed_drivers)
    if oldest_major < REQUIRED_DRIVER_MAJOR:
        return CheckResult(
            "NVIDIA driver/CUDA",
            False,
            f"driver {oldest_version} is older than the required R580+ "
            "(CUDA 13.x) baseline; upgrade the NVIDIA driver on the target host, "
            "or rebuild the worker images on the connected build host with "
            "alternate PyTorch/vLLM CUDA pins for this driver (see "
            "docs/deployment.md)",
        )
    if info.cuda is None:
        return CheckResult(
            "NVIDIA driver/CUDA",
            False,
            f"could not determine the CUDA version reported by nvidia-smi "
            f"({info.cuda_error}); required R580+ with CUDA 13.x baseline",
        )
    cuda_major, cuda_minor = info.cuda
    if cuda_major < REQUIRED_CUDA_MAJOR:
        return CheckResult(
            "NVIDIA driver/CUDA",
            False,
            f"nvidia-smi reports CUDA {cuda_major}.{cuda_minor}, below the required "
            "CUDA 13.x baseline (driver R580+); upgrade the driver or rebuild the "
            "worker images with alternate runtime pins on the connected build host",
        )
    unique_drivers = ", ".join(sorted(set(info.driver_versions)))
    return CheckResult(
        "NVIDIA driver/CUDA",
        True,
        f"driver {unique_drivers} (>= R580), CUDA {cuda_major}.{cuda_minor} "
        "(13.x baseline)",
    )


def _check_gpu_count(info: _GpuInfo, *, expected: int) -> CheckResult:
    if not info.query_ok:
        return CheckResult(
            "Visible NVIDIA GPUs",
            False,
            f"cannot list visible GPUs because nvidia-smi failed: "
            f"{info.query_error}; verify the NVIDIA driver and GPU visibility",
        )
    found = len(info.names)
    if found < expected:
        names = ", ".join(info.names) if info.names else "none"
        return CheckResult(
            "Visible NVIDIA GPUs",
            False,
            f"found {found} visible NVIDIA GPU(s) ({names}), expected at least "
            f"{expected}; expose the host GPUs to Docker/NVIDIA runtime "
            "(`nvidia-smi`, NVIDIA_VISIBLE_DEVICES), or set --expected-gpus for "
            "a smaller host",
        )
    detail = ", ".join(info.names)
    extra = " (more than expected)" if found > expected else ""
    return CheckResult(
        "Visible NVIDIA GPUs",
        True,
        f"{found} visible NVIDIA GPU(s), expected {expected}{extra}: {detail}",
    )


def _check_docker_engine(probes: PreflightProbes) -> tuple[CheckResult, Path]:
    root_path = Path(DEFAULT_DOCKER_ROOT)
    root_result = probes.run(
        ["docker", "info", "--format", "{{.DockerRootDir}}"]
    )
    if root_result.returncode == 0:
        candidate = root_result.stdout.strip()
        if candidate:
            root_path = Path(candidate)
    result = probes.run(
        ["docker", "version", "--format", "{{.Server.Version}}"]
    )
    if result.returncode == 0:
        version = result.stdout.strip() or "unknown version"
        return (
            CheckResult("Docker Engine", True, f"Docker Engine {version} is reachable"),
            root_path,
        )
    detail = result.detail or "docker version failed with no diagnostic"
    if result.returncode in (126, 127) or "not found" in detail.lower():
        message = (
            f"Docker Engine is not installed or `docker` is not on PATH ({detail}); "
            "install Docker Engine and the Compose plugin on the Ubuntu host"
        )
    else:
        message = (
            f"Docker Engine daemon is not reachable ({detail}); start it with "
            "`sudo systemctl start docker`, run as a user in the `docker` group "
            "(or with sudo), and verify `docker version`"
        )
    return CheckResult("Docker Engine", False, message), root_path


def _check_compose(probes: PreflightProbes) -> CheckResult:
    result = probes.run(["docker", "compose", "version", "--short"])
    if result.returncode == 0:
        version = result.stdout.strip() or "v2"
        return CheckResult(
            "Docker Compose plugin",
            True,
            f"docker compose {version} is available",
        )
    detail = result.detail or "docker compose failed with no diagnostic"
    return CheckResult(
        "Docker Compose plugin",
        False,
        f"Docker Compose v2 plugin is unavailable ({detail}); install "
        "`docker-compose-plugin` on Ubuntu and verify `docker compose version`",
    )


def _check_nvidia_runtime(probes: PreflightProbes) -> CheckResult:
    info = probes.run(
        ["docker", "info", "--format", "{{json .Runtimes}}"]
    )
    if info.returncode != 0:
        detail = info.detail or "docker info failed"
        return CheckResult(
            "NVIDIA Container Toolkit/runtime",
            False,
            f"cannot inspect Docker runtimes ({detail}); ensure Docker is running "
            "and the NVIDIA Container Toolkit is installed",
        )
    raw = info.stdout.strip()
    try:
        runtimes = json.loads(raw) if raw else {}
    except json.JSONDecodeError as exc:
        return CheckResult(
            "NVIDIA Container Toolkit/runtime",
            False,
            f"could not parse `docker info` Runtimes output ({exc}); verify the "
            "NVIDIA Container Toolkit installation and Docker configuration",
        )
    if not isinstance(runtimes, dict) or "nvidia" not in runtimes:
        found = ", ".join(sorted(runtimes)) if isinstance(runtimes, dict) else "unknown"
        return CheckResult(
            "NVIDIA Container Toolkit/runtime",
            False,
            f"Docker has no registered `nvidia` runtime (found: {found}); install "
            "NVIDIA Container Toolkit, run "
            "`sudo nvidia-ctk runtime configure --runtime=docker`, restart Docker, "
            "and verify `docker info --format '{{json .Runtimes}}'`",
        )

    toolkit_version = ""
    for command in (
        ["nvidia-ctk", "--version"],
        ["nvidia-container-cli", "--version"],
    ):
        result = probes.run(command)
        if result.returncode == 0:
            toolkit_version = (result.stdout or result.stderr).strip()
            break
    if not toolkit_version:
        return CheckResult(
            "NVIDIA Container Toolkit/runtime",
            False,
            "Docker lists the nvidia runtime but neither `nvidia-ctk` nor "
            "`nvidia-container-cli` is available; install the "
            "`nvidia-container-toolkit` package and verify the nvidia runtime",
        )
    return CheckResult(
        "NVIDIA Container Toolkit/runtime",
        True,
        f"nvidia runtime registered; {toolkit_version.splitlines()[0]}",
    )


def _read_toml(
    probes: PreflightProbes, path: Path, label: str
) -> tuple[dict[str, Any] | None, str | None]:
    try:
        text = probes.read_text(path)
    except (OSError, UnicodeDecodeError) as exc:
        return None, (
            f"cannot read {label} {path}: {exc}; copy the bundled example file "
            "into config/ and edit it for this host"
        )
    try:
        parsed = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        return None, f"cannot parse {label} {path}: {exc}"
    if not isinstance(parsed, dict):
        return None, f"cannot parse {label} {path}: root must be a table"
    return parsed, None


def _int_port(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    if not (1 <= value <= 65535):
        return None
    return int(value)


def _check_gateway_config(
    probes: PreflightProbes, bundle_dir: Path
) -> tuple[CheckResult, _GatewayConfig]:
    path = bundle_dir / "config" / "gateway.toml"
    raw, error = _read_toml(probes, path, "gateway configuration")
    if raw is None:
        return (
            CheckResult(
                "Gateway configuration",
                False,
                error or f"cannot read gateway configuration {path}",
            ),
            _GatewayConfig(),
        )

    errors: list[str] = []
    server_port = DEFAULT_SERVER_PORT
    server = raw.get("server", {})
    if not isinstance(server, dict):
        errors.append("[server] must be a table")
    else:
        parsed_server_port = _int_port(server.get("port", DEFAULT_SERVER_PORT))
        if parsed_server_port is None:
            errors.append("[server] port must be an integer in 1..65535")
        else:
            server_port = parsed_server_port

    ops_port = DEFAULT_OPS_PORT
    ops = raw.get("ops", {})
    if not isinstance(ops, dict):
        errors.append("[ops] must be a table")
    else:
        parsed_ops_port = _int_port(ops.get("port", DEFAULT_OPS_PORT))
        if parsed_ops_port is None:
            errors.append("[ops] port must be an integer in 1..65535")
        else:
            ops_port = parsed_ops_port

    state_directory = Path(DEFAULT_STATE_DIRECTORY)
    state = raw.get("state")
    if not isinstance(state, dict):
        errors.append('missing [state] table with an absolute directory = "/var/lib/asr"')
    else:
        raw_directory = state.get("directory")
        if not isinstance(raw_directory, str) or not raw_directory.strip():
            errors.append("[state] directory must be a non-empty absolute path")
        else:
            candidate = Path(raw_directory)
            if not candidate.is_absolute():
                errors.append(
                    f"[state] directory {raw_directory!r} must be absolute because "
                    "Compose bind-mounts the host path at the same container path"
                )
            else:
                state_directory = candidate

    manifest = raw.get("manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("path"), str):
        errors.append("missing [manifest] path = \"models.toml\"")

    if errors:
        return (
            CheckResult(
                "Gateway configuration",
                False,
                f"invalid {path}: " + "; ".join(errors),
            ),
            _GatewayConfig(
                server_port=server_port,
                ops_port=ops_port,
                state_directory=state_directory,
            ),
        )
    return (
        CheckResult(
            "Gateway configuration",
            True,
            f"ports {server_port}/{ops_port}, state {state_directory}",
        ),
        _GatewayConfig(
            server_port=server_port,
            ops_port=ops_port,
            state_directory=state_directory,
        ),
    )


def _check_supervisor_config(
    probes: PreflightProbes, bundle_dir: Path
) -> tuple[CheckResult, _SupervisorConfig]:
    path = bundle_dir / "config" / "supervisor.toml"
    raw, error = _read_toml(probes, path, "supervisor configuration")
    if raw is None:
        return (
            CheckResult(
                "Supervisor configuration",
                False,
                error or f"cannot read supervisor configuration {path}",
            ),
            _SupervisorConfig(),
        )

    errors: list[str] = []
    state_directory: Path | None = None
    state = raw.get("state")
    if not isinstance(state, dict):
        errors.append('missing [state] table with directory = "/var/lib/asr"')
    else:
        raw_directory = state.get("directory")
        if not isinstance(raw_directory, str) or not raw_directory.strip():
            errors.append("[state] directory must be a non-empty absolute path")
        else:
            candidate = Path(raw_directory)
            if not candidate.is_absolute():
                errors.append(
                    f"[state] directory {raw_directory!r} must be absolute"
                )
            else:
                state_directory = candidate

    manifest = raw.get("manifest")
    if not isinstance(manifest, dict) or not isinstance(manifest.get("path"), str):
        errors.append('missing [manifest] path = "/etc/asr/models.toml"')

    images: dict[str, str] | None = None
    docker = raw.get("docker")
    if docker is not None:
        if not isinstance(docker, dict):
            errors.append("[docker] must be a table")
        elif "images" in docker:
            raw_images = docker.get("images")
            if not isinstance(raw_images, dict):
                errors.append("[docker.images] must be a table of adapter = image")
            else:
                parsed_images: dict[str, str] = {}
                for adapter, raw_image in raw_images.items():
                    adapter_name = str(adapter)
                    if adapter_name not in ADAPTERS:
                        errors.append(
                            f"unknown adapter {adapter_name!r} in [docker.images]; "
                            f"known adapters: {', '.join(sorted(ADAPTERS))}"
                        )
                    if not isinstance(raw_image, str) or not raw_image.strip():
                        errors.append(
                            f"[docker.images] {adapter_name} must be a non-empty "
                            "pinned image tag"
                        )
                        continue
                    image = raw_image.strip()
                    last = image.rsplit("/", 1)[-1]
                    if image.endswith(":latest") or ("@" not in last and ":" not in last):
                        errors.append(
                            f"[docker.images] {adapter_name} image {image!r} must be "
                            "pinned to a tag or digest (not :latest or untagged)"
                        )
                    parsed_images[adapter_name] = image
                images = parsed_images

    if errors:
        return (
            CheckResult(
                "Supervisor configuration",
                False,
                f"invalid {path}: " + "; ".join(errors),
            ),
            _SupervisorConfig(
                state_directory=state_directory, images=images, valid=False
            ),
        )
    return (
        CheckResult(
            "Supervisor configuration",
            True,
            f"state {state_directory}, pinned image allowlist configured",
        ),
        _SupervisorConfig(
            state_directory=state_directory, images=images, valid=True
        ),
    )


def _check_manifest(path: Path) -> tuple[CheckResult, Manifest | None]:
    if not path.is_file():
        return (
            CheckResult(
                "Model manifest",
                False,
                f"model manifest is missing: {path}; copy config/models.example.toml "
                "to config/models.toml, set absolute paths, and enable the models "
                "for this host",
            ),
            None,
        )
    try:
        manifest = load_manifest(path, log_warnings=False)
    except ManifestError as exc:
        return (
            CheckResult(
                "Model manifest",
                False,
                f"{exc}; fix enabled model paths/snapshot directories and GPU "
                f"reservations in {path}. Disabled templates are ignored",
            ),
            None,
        )
    enabled = sum(1 for entry in manifest.models if entry.enabled)
    return (
        CheckResult(
            "Model manifest",
            True,
            f"{path}: {len(manifest.models)} model(s), {enabled} enabled; snapshot "
            "files and GPU reservations validated",
        ),
        manifest,
    )


def _manifest_warnings(manifest: Manifest) -> list[str]:
    return validate_manifest(manifest)


def _check_worker_image_allowlist(
    supervisor: _SupervisorConfig, manifest: Manifest
) -> CheckResult:
    images = supervisor.images if supervisor.images is not None else DEFAULT_IMAGE_ALLOWLIST
    issues: list[str] = []
    used: list[str] = []
    for entry in manifest.models:
        if not entry.enabled:
            continue
        image = images.get(entry.adapter)
        if image is None:
            issues.append(
                f"enabled model {entry.id!r} uses adapter {entry.adapter!r} but "
                "[docker.images] has no pinned image for it in config/supervisor.toml"
            )
            continue
        used.append(f"{entry.adapter}={image}")
        if image not in DOCKER_IMAGES:
            issues.append(
                f"enabled model {entry.id!r} maps adapter {entry.adapter!r} to "
                f"image {image}, which is not included in the offline bundle "
                f"(bundled images: {', '.join(sorted(DOCKER_IMAGES))})"
            )
    if issues:
        return CheckResult(
            "Supervisor worker image allowlist",
            False,
            "; ".join(issues) + ". Use a bundled worker image or rebuild the bundle.",
        )
    if not used:
        return CheckResult(
            "Supervisor worker image allowlist",
            True,
            "no enabled models yet; worker images will be checked when models are enabled",
        )
    return CheckResult(
        "Supervisor worker image allowlist",
        True,
        "; ".join(sorted(set(used))),
    )


def _check_disk_space(
    probes: PreflightProbes,
    *,
    state_directory: Path,
    docker_root: Path,
    min_free_gb: float,
) -> CheckResult:
    threshold_bytes = int(min_free_gb * 1024**3)
    locations: list[tuple[str, Path]] = [
        ("state", state_directory),
        ("Docker root", docker_root),
    ]
    seen: set[str] = set()
    issues: list[str] = []
    details: list[str] = []
    for label, path in locations:
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        try:
            free = probes.disk_free_bytes(path)
        except OSError as exc:
            issues.append(f"cannot determine free space at {label} path {path}: {exc}")
            continue
        details.append(f"{label} {path}: {format_bytes(free)} free")
        if free < threshold_bytes:
            issues.append(
                f"{label} path {path} has {format_bytes(free)} free, below the "
                f"required {min_free_gb:g} GiB; free disk space (inspect "
                "`docker system df` and old state) or lower --min-free-disk-gb"
            )
    if issues:
        return CheckResult("Free disk space", False, "; ".join(issues))
    return CheckResult(
        "Free disk space",
        True,
        f"{'; '.join(details)} (minimum {min_free_gb:g} GiB)",
    )


def _check_port(
    probes: PreflightProbes,
    *,
    name: str,
    host: str,
    port: int,
    setting: str,
) -> CheckResult:
    try:
        available, detail = probes.port_available(host, port)
    except OSError as exc:
        available, detail = False, str(exc)
    if available:
        return CheckResult(name, True, f"TCP {host}:{port} is available")
    return CheckResult(
        name,
        False,
        f"TCP {host}:{port} is unavailable ({detail or 'bind failed'}); stop the "
        f"process using it (`sudo ss -ltnp 'sport = :{port}'`) or change {setting}",
    )


def _is_placeholder(value: str) -> bool:
    lowered = value.strip().lower()
    if not lowered:
        return True
    return any(
        marker in lowered
        for marker in ("replace-me", "replace-with", "changeme", "placeholder")
    )


def _check_secrets(
    probes: PreflightProbes,
    path: Path,
    *,
    expected_uid: int,
    manifest: Manifest | None,
) -> CheckResult:
    issues: list[str] = []
    metadata = probes.stat(path)
    if metadata is None:
        return CheckResult(
            "Secrets file",
            False,
            f"secrets file is missing: {path}; copy config/secrets.example.toml to "
            "config/secrets.toml, replace every placeholder with strong random "
            f"values, then chown {expected_uid}:{expected_uid} {path} and chmod 600 {path}",
        )
    mode = metadata.mode & 0o777
    if not metadata.is_regular:
        issues.append(f"{path} must be a regular file")
    if metadata.uid != expected_uid:
        issues.append(
            f"owned by UID {metadata.uid}, expected {expected_uid}; run "
            f"`sudo chown {expected_uid}:{expected_uid} {path}`"
        )
    if mode & 0o077:
        issues.append(
            f"mode {mode:04o} allows group/other access; run `sudo chmod 600 {path}`"
        )
    if not (mode & 0o400):
        issues.append(
            f"mode {mode:04o} is not owner-readable; run `sudo chmod 600 {path}`"
        )

    if metadata.is_regular:
        try:
            text = probes.read_text(path)
        except (OSError, UnicodeDecodeError) as exc:
            issues.append(f"cannot read {path}: {exc}")
        else:
            try:
                raw = tomllib.loads(text)
            except tomllib.TOMLDecodeError as exc:
                issues.append(f"cannot parse {path}: {exc}")
            else:
                issues.extend(_validate_secrets_content(raw, manifest))

    if issues:
        return CheckResult("Secrets file", False, "; ".join(issues))
    return CheckResult(
        "Secrets file",
        True,
        f"{path} owner {expected_uid}, mode {mode:04o}, placeholders replaced",
    )


def _validate_secrets_content(
    raw: dict[str, Any], manifest: Manifest | None
) -> list[str]:
    issues: list[str] = []
    unknown_top = sorted(set(raw) - {"api", "worker", "admin"})
    if unknown_top:
        issues.append(
            "unknown top-level secrets field(s): "
            + ", ".join(repr(name) for name in unknown_top)
        )

    api = raw.get("api")
    if not isinstance(api, dict):
        issues.append('missing [api] table with keys = [{ label = "...", key = "..." }]')
    else:
        extra_api = sorted(set(api) - {"keys"})
        if extra_api:
            issues.append(
                f"unknown field(s) in [api]: {', '.join(repr(name) for name in extra_api)}"
            )
        keys = api.get("keys")
        if not isinstance(keys, list) or not keys:
            issues.append("[api] keys must be a non-empty list")
        else:
            labels: list[str] = []
            values: list[str] = []
            known_references = (
                manifest.known_references if manifest is not None else None
            )
            api_key_fields = {
                "label",
                "key",
                "allowed_models",
                "rate_limit_per_minute",
            }
            for index, item in enumerate(keys):
                if not isinstance(item, dict):
                    issues.append(f"api.keys[{index}] must be a table")
                    continue
                extra_key_fields = sorted(set(item) - api_key_fields)
                if extra_key_fields:
                    issues.append(
                        f"api.keys[{index}] has unknown field(s): "
                        + ", ".join(repr(name) for name in extra_key_fields)
                    )
                label = item.get("label")
                key = item.get("key")
                if not isinstance(label, str) or not label.strip():
                    issues.append(f"api.keys[{index}].label must be a non-empty string")
                else:
                    if label in labels:
                        issues.append(f"duplicate API key label {label!r}")
                    labels.append(label)
                if not isinstance(key, str) or not key.strip():
                    issues.append(f"api.keys[{index}].key must be a non-empty string")
                else:
                    if _is_placeholder(key):
                        issues.append(
                            f"api.keys[{index}].key still uses an example placeholder; "
                            "generate a strong random key"
                        )
                    if key in values:
                        issues.append("API keys must not share the same value")
                    values.append(key)
                rate_limit = item.get("rate_limit_per_minute")
                if rate_limit is not None and (
                    isinstance(rate_limit, bool)
                    or not isinstance(rate_limit, int)
                    or rate_limit < 1
                ):
                    issues.append(
                        f"api.keys[{index}].rate_limit_per_minute must be an integer >= 1"
                    )
                allowed_models = item.get("allowed_models")
                if allowed_models is not None:
                    if not isinstance(allowed_models, list) or any(
                        not isinstance(ref, str) for ref in allowed_models
                    ):
                        issues.append(
                            f"api.keys[{index}].allowed_models must be a list of model IDs"
                        )
                    else:
                        for ref in allowed_models:
                            try:
                                validate_model_reference(
                                    ref, label="allowed model"
                                )
                            except ValueError as exc:
                                issues.append(
                                    f"api.keys[{index}].allowed_models: {exc}"
                                )
                        if known_references is not None:
                            unknown = sorted(
                                set(allowed_models) - known_references
                            )
                            if unknown:
                                issues.append(
                                    f"api.keys[{index}].allowed_models has unknown "
                                    f"model reference(s): {', '.join(unknown)}"
                                )

    worker = raw.get("worker")
    if not isinstance(worker, dict):
        issues.append('missing [worker] table with internal_token = "..."')
    else:
        extra_worker = sorted(set(worker) - {"internal_token"})
        if extra_worker:
            issues.append(
                "unknown field(s) in [worker]: "
                + ", ".join(repr(name) for name in extra_worker)
            )
        token = worker.get("internal_token")
        if not isinstance(token, str) or not token.strip():
            issues.append("[worker] internal_token must be a non-empty string")
        elif _is_placeholder(token):
            issues.append(
                "[worker] internal_token still uses an example placeholder; "
                "generate a strong random internal token"
            )

    admin = raw.get("admin")
    if admin is not None:
        if not isinstance(admin, dict):
            issues.append("[admin] must be a table when present")
        else:
            extra_admin = sorted(set(admin) - {"label", "key"})
            if extra_admin:
                issues.append(
                    "unknown field(s) in [admin]: "
                    + ", ".join(repr(name) for name in extra_admin)
                )
            admin_key = admin.get("key")
            if not isinstance(admin_key, str) or not admin_key.strip():
                issues.append("[admin] key must be a non-empty string")
            elif _is_placeholder(admin_key):
                issues.append(
                    "[admin] key still uses an example placeholder; generate a "
                    "strong random admin key"
                )
            label = admin.get("label", "admin")
            if not isinstance(label, str) or not label.strip():
                issues.append("[admin] label must be a non-empty string")
    return issues


# -- CLI -------------------------------------------------------------------


def build_parser(default_bundle_dir: Path) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only target-host preflight for the offline ASR deployment. "
            "Checks Ubuntu, Docker Engine/Compose, NVIDIA driver R580+/CUDA 13.x, "
            "NVIDIA Container Toolkit/runtime, visible GPUs, disk, ports, configs, "
            "model manifest/snapshots/reservations, and secrets presence/permissions. "
            "Never modifies the host."
        )
    )
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=default_bundle_dir,
        help=f"offline bundle root directory (default: {default_bundle_dir})",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="model manifest path (default: <bundle-dir>/config/models.toml)",
    )
    parser.add_argument(
        "--expected-gpus",
        type=int,
        default=DEFAULT_EXPECTED_GPUS,
        help=f"minimum visible NVIDIA GPU count (default: {DEFAULT_EXPECTED_GPUS})",
    )
    parser.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=DEFAULT_MIN_FREE_DISK_GB,
        help=(
            "minimum free disk space on state and Docker root "
            f"(default: {DEFAULT_MIN_FREE_DISK_GB:g} GiB)"
        ),
    )
    parser.add_argument(
        "--expected-secrets-uid",
        type=int,
        default=DEFAULT_EXPECTED_SECRETS_UID,
        help=(
            "UID that must own config/secrets.toml "
            f"(default: {DEFAULT_EXPECTED_SECRETS_UID}, the gateway UID)"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "run checks with simulated healthy host probes (no Docker/GPU/OS "
            "requirements) while still validating real bundle config, manifest, "
            "snapshots, and secrets content"
        ),
    )
    return parser


def preflight_main(
    argv: Sequence[str] | None = None,
    *,
    default_bundle_dir: Path,
    printer: Any = print,
) -> int:
    parser = build_parser(default_bundle_dir)
    args = parser.parse_args(argv)
    if args.expected_gpus < 1:
        parser.error("--expected-gpus must be at least 1")
    if args.min_free_disk_gb < 0:
        parser.error("--min-free-disk-gb must be non-negative")
    if args.expected_secrets_uid < 0:
        parser.error("--expected-secrets-uid must be non-negative")
    bundle_dir = Path(args.bundle_dir)
    if not bundle_dir.is_absolute():
        bundle_dir = Path.cwd() / bundle_dir
    manifest_path = args.manifest
    if manifest_path is not None and not manifest_path.is_absolute():
        manifest_path = Path.cwd() / manifest_path
    options = PreflightOptions(
        bundle_dir=bundle_dir,
        manifest_path=manifest_path,
        expected_gpus=args.expected_gpus,
        min_free_disk_gb=args.min_free_disk_gb,
        expected_secrets_uid=args.expected_secrets_uid,
        dry_run=args.dry_run,
    )
    try:
        report = run_preflight(options, printer=printer)
    except DeploymentError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0 if report.ok else 1


__all__ = [
    "CheckResult",
    "DEFAULT_EXPECTED_GPUS",
    "DEFAULT_MIN_FREE_DISK_GB",
    "DryRunProbes",
    "FileStat",
    "PreflightOptions",
    "PreflightProbes",
    "PreflightReport",
    "build_parser",
    "evaluate_preflight",
    "preflight_main",
    "run_preflight",
]
